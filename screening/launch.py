"""One fixed-budget supervisor for all four isolated arms. No continuation path."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil

import run_slm
from benchmark_eval.prepare import ROOT
from benchmark_eval.runner import admission
from benchmark_eval.storage import read_plan, sha, write, write_text
from slm_perf.gpu_lease import FD_ENV, GPULease

from .prepare import (
    ARMS,
    CHECKPOINT,
    CHECKPOINT_SHA256,
    MODEL,
    RECIPE,
    need,
    original_inputs,
    verify_inputs,
)

PHASES = [a + '-' + mode for mode in ('train', 'evaluate') for a in ARMS]


def inputs(run):
    paths = [
        ROOT / n
        for n in (
            'uv.lock',
            'run_defaults.json',
            'run_slm.py',
            'pyproject.toml',
            'tools/inspect_math_targets.py',
        )
    ]
    for folder in ('slm', 'slm_perf', 'screening', 'prompt_study', 'benchmark_eval', 'benchmark_expansion'):
        paths.extend((ROOT / folder).glob('*.py'))
    paths.extend(
        [MODEL / 'config.json', MODEL / 'tokenizer.json', CHECKPOINT.parent / 'model_config.json', CHECKPOINT]
    )
    paths.extend(run / n for n in ['draws.json', 'coverage.json', *[a + '.npy' for a in ARMS]])
    return paths


def freeze(run):
    need(not (run / 'plan.json').exists(), 'Plan already exists')
    coverage = json.loads((run / 'coverage.json').read_bytes())
    need(
        coverage['development']['tasks'] == 1269 and coverage['development']['scored'] == 1064,
        'Incomplete development',
    )
    need(sha(CHECKPOINT) == CHECKPOINT_SHA256, 'Checkpoint changed')
    plan = dict(
        recipe=RECIPE, phases=PHASES, inputs={str(p): sha(p) for p in inputs(run)}, original=original_inputs()
    )
    write(run / 'plan.json', plan)
    print(sha(run / 'plan.json'))


def verify(run, digest, full=False):
    plan, _ = read_plan(run, digest)
    need(
        plan['phases'] == PHASES and plan['recipe'] == RECIPE and plan['original'] == original_inputs(),
        'Invalid plan',
    )
    need(set(plan['inputs']) == {str(p) for p in inputs(run)}, 'Incomplete input inventory')
    need(plan['inputs'][str(CHECKPOINT)] == CHECKPOINT_SHA256, 'Base checkpoint mismatch')
    verify_inputs(plan['inputs'])
    if full:
        verify_inputs(plan['original'])


def unused(run):
    return not any(
        (run / n).exists() for n in ('authorization.json', 'status.json', 'STOP', 'performance', *ARMS)
    )


def child(run, phase, digest):
    from slm_perf import __main__ as perf
    from slm_perf import instrument

    need(FD_ENV in os.environ, 'Missing parent lease')
    auth = json.loads((run / 'authorization.json').read_bytes())
    need(auth['parent'] == os.getppid() and auth['plan_sha256'] == digest, 'Invalid parent')
    verify(run, digest)
    args = run_slm.command(['--run', str(run), '--module', 'slm.train', '--phase', phase], session=phase)
    need(args[args.index('--mode') + 1] == 'light', 'Light monitoring required')
    # Use the project launcher configuration without editing its frozen module list.
    args[args.index('--module') + 1] = 'screening.worker'
    instrument.MODULES.add('screening.worker')
    perf.GPU_MODULES.add('screening.worker')
    sys.argv = ['slm_perf', *args[3:]]
    perf.main()


def check(run, auth):
    need(time.time() < auth['deadline'] and time.monotonic() < auth['end_monotonic'], 'Hard deadline')
    need(not (run / 'STOP').exists(), 'STOP requested')
    admission()


def supervise(run, digest, budget):
    need(budget == RECIPE['wall_seconds'] and unused(run), 'Wrong budget or used run')
    with GPULease() as lease:
        need(unused(run), 'Existing attempt')
        admission()
        need(psutil.virtual_memory().available >= 12 * 1024**3, 'Insufficient memory')
        start, mono = time.time(), time.monotonic()
        auth = dict(
            start=start,
            deadline=start + budget,
            end_monotonic=mono + budget,
            parent=os.getpid(),
            budget_seconds=budget,
            plan_sha256=digest,
            explicit_start=True,
            automatic_retry=False,
            available_bytes=psutil.virtual_memory().available,
        )
        verify(run, digest, full=True)
        check(run, auth)
        with (run / 'authorization.json').open('x') as out:
            json.dump(auth, out)
            out.flush()
            os.fsync(out.fileno())
        state = dict(status='running', phase='admission', completed=[], deadline=auth['deadline'])

        def emit(**kw):
            state.update(kw, heartbeat=time.time())
            write(run / 'status.json', state)

        def interrupt(signum, frame):
            raise InterruptedError('Signal ' + str(signum))

        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, interrupt)
        caffeine = None
        try:
            caffeine = subprocess.Popen(['/usr/bin/caffeinate', '-i', '-w', str(os.getpid())])
            for phase in PHASES:
                check(run, auth)
                emit(phase=phase)
                with (run / (phase + '.log')).open('x') as log:
                    p = subprocess.Popen(
                        [
                            sys.executable,
                            '-m',
                            'screening.launch',
                            'child',
                            '--run',
                            str(run),
                            '--phase',
                            phase,
                            '--plan-sha256',
                            digest,
                        ],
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
                            p.terminate()
                            try:
                                p.wait(timeout=3)
                            except subprocess.TimeoutExpired:
                                p.kill()
                                p.wait()
                timing = json.loads((run / 'performance' / phase / 'timings.json').read_bytes())
                need(timing['mode'] == 'light' and timing['status'] == 'completed', 'Monitoring failure')
                state['completed'].append(phase)
            verify(run, digest, full=True)
            check(run, auth)
            emit(status='completed', phase='finished')
        except BaseException as exc:
            write_text(run / 'STOP', 'Closed attempt. No automatic retry.\n')
            emit(status='stopped', error=str(exc))
            raise
        finally:
            if caffeine is not None and caffeine.poll() is None:
                caffeine.terminate()
                caffeine.wait(timeout=5)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest='mode', required=True)
    for name in ('freeze', 'check', 'start', 'child'):
        cmd = sub.add_parser(name, allow_abbrev=False)
        cmd.add_argument('--run', type=Path, required=True)
        if name != 'freeze':
            cmd.add_argument('--plan-sha256', required=True)
        if name == 'start':
            cmd.add_argument('--budget-seconds', type=int, required=True)
        if name == 'child':
            cmd.add_argument('--phase', choices=PHASES, required=True)
    a = parser.parse_args()
    run = a.run.resolve()
    if a.mode == 'freeze':
        freeze(run)
    elif a.mode == 'check':
        need(unused(run), 'Used plan')
        verify(run, a.plan_sha256, full=True)
        print('Unused plan verified')
    elif a.mode == 'start':
        supervise(run, a.plan_sha256, a.budget_seconds)
    else:
        child(run, a.phase, a.plan_sha256)


if __name__ == '__main__':
    main()
