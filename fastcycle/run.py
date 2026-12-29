"""Freeze and supervise single-use monitored development experiments."""

import argparse
import importlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil

import run_slm
from benchmark_eval.backends import stop_process
from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import markers, read_plan, sha, write, write_text
from screening.prepare import need, original_inputs, verify_inputs
from slm_perf.gpu_lease import FD_ENV, GPULease
from tools.screen_report import read, resources, timestamp

from .admission import admission, check


def inputs(study, run):
    paths = [
        ROOT / n
        for n in (
            'uv.lock',
            'run_defaults.json',
            'run_slm.py',
            'pyproject.toml',
            'tools/screen_report.py',
            'tools/inspect_math_targets.py',
            'fastcycle/__init__.py',
            'fastcycle/run.py',
            'fastcycle/admission.py',
        )
    ]
    for folder in (
        'slm',
        'slm_perf',
        'screening',
        'prompt_study',
        'benchmark_eval',
        'benchmark_expansion',
        'arithmetic',
    ):
        paths.extend((ROOT / folder).glob('*.py'))
    paths.extend([Path(study.__file__), *study.inputs(run)])
    return {str(p): sha(p) for p in paths}


def verify(study, run, digest, full=True):
    plan, _ = read_plan(run, digest)
    need(plan['recipe'] == study.RECIPE and plan['module'] == study.__name__, 'Experiment drift')
    need(plan['inputs'] == inputs(study, run), 'Frozen experiment changed')
    if full:
        verify_inputs(original_inputs())
    return plan


def prepare(study, run):
    verify_inputs(original_inputs())
    run.mkdir(mode=0o700, exist_ok=False)
    coverage = study.prepare(run)
    plan = dict(module=study.__name__, recipe=study.RECIPE, inputs=inputs(study, run), coverage=coverage)
    write(run / 'plan.json', plan)
    digest = sha(run / 'plan.json')
    verify(study, run, digest)
    return dict(plan_sha256=digest, recipe=study.RECIPE, coverage=coverage, inputs=len(plan['inputs']))


def child(study, run, digest, phase):
    from slm_perf import __main__ as perf
    from slm_perf import instrument

    auth = read(run / 'authorization.json')
    need(
        FD_ENV in os.environ and auth['parent'] == os.getppid() and auth['plan_sha256'] == digest,
        'Invalid parent',
    )
    need(read(run / 'status.json')['phase'] == phase, 'Wrong phase')
    verify(study, run, digest, False)
    check(run, auth)
    module = study.worker(phase)
    args = run_slm.command(['--run', str(run), '--module', 'slm.train', '--phase', phase], session=phase)
    need(args[args.index('--mode') + 1] == 'light', 'Monitoring required')
    args[args.index('--module') + 1] = module
    instrument.MODULES.add(module)
    perf.GPU_MODULES.add(module)
    sys.argv = ['slm_perf', *args[3:]]
    perf.main()


def monitor(run, phase, module):
    t = read(run / 'performance' / phase / 'timings.json')
    need(
        t['mode'] == 'light'
        and t['status'] == 'completed'
        and not t['errors']
        and t['metadata']['module'] == module
        and t['metadata']['arguments'] == ['--run', str(run), '--phase', phase],
        'Incomplete phase monitoring',
    )
    return t


def start(study, run, digest, budget):
    need(
        budget == study.RECIPE['seconds'] and not markers(run) and not (run / 'authorization.json').exists(),
        'Invalid budget or used plan',
    )
    with GPULease() as lease:
        started, mono = time.time(), time.monotonic()
        servers = admission()
        available = psutil.virtual_memory().available
        need(available >= 12 * 2**30, 'Insufficient memory')
        auth = dict(
            start=started,
            deadline=started + budget,
            end_monotonic=mono + budget,
            parent=os.getpid(),
            available_bytes=available,
            idle_ollama_servers=servers,
            plan_sha256=digest,
            budget_seconds=budget,
            explicit_start=True,
            automatic_retry=False,
        )
        verify(study, run, digest)
        check(run, auth)
        need(
            not markers(run)
            and not (run / 'authorization.json').exists()
            and not (run / 'performance').exists(),
            'Used campaign',
        )
        with (run / 'authorization.json').open('x') as out:
            json.dump(auth, out)
            out.flush()
            os.fsync(out.fileno())
        state = dict(status='running', completed=[], deadline=auth['deadline'])

        def emit(**kw):
            state.update(kw, heartbeat=time.time())
            write(run / 'status.json', state)

        def interrupt(sig, frame):
            raise InterruptedError(str(sig))

        old = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM)}
        caffeine = None
        try:
            caffeine = subprocess.Popen(['/usr/bin/caffeinate', '-i', '-w', str(os.getpid())])
            for phase in study.RECIPE['phases']:
                check(run, auth)
                emit(phase=phase)
                cmd = [
                    sys.executable,
                    '-m',
                    'fastcycle.run',
                    'child',
                    '--study',
                    study.__name__.split('.')[-1],
                    '--run',
                    str(run),
                    '--plan-sha256',
                    digest,
                    '--phase',
                    phase,
                ]
                with (run / (phase + '.log')).open('x') as log:
                    p = subprocess.Popen(
                        cmd,
                        cwd=ROOT,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        **lease.child_options(),
                    )
                    try:
                        while p.poll() is None:
                            check(run, auth)
                            remaining = min(
                                auth['deadline'] - time.time(), auth['end_monotonic'] - time.monotonic()
                            )
                            try:
                                p.wait(timeout=max(0, min(2, remaining)))
                            except subprocess.TimeoutExpired:
                                pass
                        need(p.returncode == 0, phase + ' failed')
                    finally:
                        if p.poll() is None:
                            stop_process(p)
                monitor(run, phase, study.worker(phase))
                state['completed'].append(phase)
            verify(study, run, digest)
            check(run, auth)
            emit(status='completed', phase='finished')
        except BaseException as exc:
            write_text(run / 'STOP', 'Closed attempt. No retries.\n')
            emit(status='stopped', error=str(exc))
            raise
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)
            if caffeine is not None and caffeine.poll() is None:
                caffeine.terminate()
                caffeine.wait(timeout=5)


def audit(study, run, digest):
    plan = verify(study, run, digest)
    auth = read(run / 'authorization.json')
    state = read(run / 'status.json')
    phases = study.RECIPE['phases']
    need(
        state['status'] == 'completed' and state['completed'] == phases and not (run / 'STOP').exists(),
        'Incomplete run',
    )
    begin, end = auth['start'], state['heartbeat']
    need(
        auth['plan_sha256'] == digest
        and auth['explicit_start'] is True
        and auth['automatic_retry'] is False
        and auth['budget_seconds'] == study.RECIPE['seconds']
        and begin < end <= state['deadline'] == auth['deadline'] == begin + auth['budget_seconds'],
        'Authorization mismatch',
    )
    timings = {p: monitor(run, p, study.worker(p)) for p in phases}
    return dict(
        plan_sha256=digest,
        started=timestamp(begin),
        finished=timestamp(end),
        seconds=round(end - begin, 3),
        available_gib=round(auth['available_bytes'] / 2**30, 2),
        powerwatch=resources(begin, end),
        phases={p: round(t['elapsed_seconds'], 3) for p, t in timings.items()},
        **study.report(run, plan, timings),
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('mode', choices=['prepare', 'check', 'start', 'child', 'audit'])
    parser.add_argument('--study', required=True, choices=['recognition', 'alignment'])
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase')
    parser.add_argument('--plan-sha256')
    parser.add_argument('--budget-seconds', type=int)
    args = parser.parse_args()
    study = importlib.import_module('fastcycle.' + args.study)
    run = args.run.resolve()
    need(run.parent == ROOT / 'runs', 'Private runs only')
    digest = args.plan_sha256
    need(args.mode == 'prepare' or digest, 'Expected plan hash')
    if args.mode == 'prepare':
        result = prepare(study, run)
    elif args.mode == 'check':
        need(not markers(run) and not (run / 'authorization.json').exists(), 'Used campaign')
        verify(study, run, digest)
        result = dict(verified=True, unused=True)
    elif args.mode == 'start':
        start(study, run, digest, args.budget_seconds)
        result = read(run / 'status.json')
    elif args.mode == 'child':
        need(args.phase in study.RECIPE['phases'], 'Invalid phase')
        return child(study, run, digest, args.phase)
    else:
        result = audit(study, run, digest)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
