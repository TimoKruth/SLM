"""One fixed-budget training phase and three monitored development evaluations."""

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
from screening.launch import check, verify
from screening.prepare import need, verify_inputs
from slm.artifacts import resolve_model
from slm_perf.gpu_lease import FD_ENV, GPULease
from tools.screen_report import read

from .design import DESIGN, PHASES, PRIOR, PRIOR_HASH, PUBLISHED, build


def inventory(run):
    files = [
        run / 'E.npy',
        run / 'coverage.json',
        PUBLISHED,
        ROOT / 'tools/screen_report.py',
        ROOT / 'reports/wording-2026-12-29/PROTOCOL.md',
        *sorted((ROOT / 'wording').glob('*.py')),
    ]
    for arm in 'AB':
        folder = PRIOR / arm
        files.extend(resolve_model(folder, 'checkpoint-0001000').inputs)
        for style in ('original', 'revised'):
            files.extend([folder / f'{style}.jsonl', folder / f'{style}.json'])
    return files


def plan(run):
    return dict(recipe=DESIGN, phases=PHASES, inputs={str(p): sha(p) for p in inventory(run)})


def validate(run, digest, full=True):
    frozen, _ = read_plan(run, digest)
    need(frozen['recipe'] == DESIGN and frozen['phases'] == PHASES, 'Invalid experiment')
    need(set(frozen['inputs']) == {str(p) for p in inventory(run)}, 'Inventory changed')
    verify_inputs(frozen['inputs'])
    verify(PRIOR, PRIOR_HASH, full=full)
    published = read(PUBLISHED)
    for arm in 'AB':
        files = resolve_model(PRIOR / arm, 'checkpoint-0001000')
        need(
            frozen['inputs'][str(files.weights)] == published['arms'][arm]['training']['weights_sha256'],
            'Control drift',
        )


def unused(run):
    return {p.name for p in run.iterdir()} == {'E.npy', 'coverage.json', 'plan.json'}


def child(run, phase, digest):
    from slm_perf import __main__ as perf
    from slm_perf import instrument

    auth = read(run / 'authorization.json')
    need(
        FD_ENV in os.environ and auth['parent'] == os.getppid() and auth['plan_sha256'] == digest,
        'Invalid parent',
    )
    validate(run, digest, full=False)
    check(run, auth)
    module = 'screening.worker' if phase == 'E-train' else 'wording.worker'
    args = run_slm.command(['--run', str(run), '--module', 'slm.train', '--phase', phase], session=phase)
    need(args[args.index('--mode') + 1] == 'light', 'Light monitoring required')
    args[args.index('--module') + 1] = module
    instrument.MODULES.add(module)
    perf.GPU_MODULES.add(module)
    sys.argv = ['slm_perf', *args[3:]]
    perf.main()


def phase_run(run, phase, auth, lease):
    cmd = [
        sys.executable,
        '-m',
        'wording.launch',
        'child',
        '--run',
        str(run),
        '--phase',
        phase,
        '--plan-sha256',
        auth['plan_sha256'],
    ]
    with (run / (phase + '.log')).open('x') as log:
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            **lease.child_options(),
        )
        try:
            while proc.poll() is None:
                check(run, auth)
                remaining = min(auth['deadline'] - time.time(), auth['end_monotonic'] - time.monotonic())
                try:
                    proc.wait(timeout=max(0, min(2, remaining)))
                except subprocess.TimeoutExpired:
                    pass
            need(proc.returncode == 0, phase + ' failed')
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    timing = read(run / 'performance' / phase / 'timings.json')
    need(
        timing['mode'] == 'light' and timing['status'] == 'completed' and not timing['errors'],
        'Monitoring failure',
    )
    if phase == 'E-train':
        need(timing['observed_training_steps'] == DESIGN['steps'], 'Incomplete training')


def start(run, digest, budget):
    need(budget == DESIGN['wall_seconds'] and unused(run), 'Wrong budget or used run')
    with GPULease() as lease:
        start, mono = time.time(), time.monotonic()
        admission()
        memory = psutil.virtual_memory().available
        need(memory >= 12 * 1024**3, 'Insufficient memory')
        auth = dict(
            start=start,
            deadline=start + budget,
            end_monotonic=mono + budget,
            parent=os.getpid(),
            budget_seconds=budget,
            plan_sha256=digest,
            explicit_start=True,
            automatic_retry=False,
            available_bytes=memory,
        )
        validate(run, digest)
        check(run, auth)
        need(unused(run), 'Existing attempt')
        with (run / 'authorization.json').open('x') as f:
            json.dump(auth, f)
            f.flush()
            os.fsync(f.fileno())
        state = dict(status='running', completed=[], deadline=auth['deadline'])

        def emit(**kw):
            state.update(kw, heartbeat=time.time())
            write(run / 'status.json', state)

        def interrupt(signum, frame):
            raise InterruptedError('Signal ' + str(signum))

        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, interrupt)
        caffeine = None
        try:
            caffeine = subprocess.Popen(['/usr/bin/caffeinate', '-i', '-w', str(os.getpid())])
            for phase in PHASES:
                check(run, auth)
                emit(phase=phase)
                phase_run(run, phase, auth, lease)
                state['completed'].append(phase)
            validate(run, digest)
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
    modes = parser.add_subparsers(dest='mode', required=True)
    for mode in ('prepare', 'check', 'start', 'child'):
        cmd = modes.add_parser(mode, allow_abbrev=False)
        cmd.add_argument('--run', type=Path, required=True)
        if mode != 'prepare':
            cmd.add_argument('--plan-sha256', required=True)
        if mode == 'child':
            cmd.add_argument('--phase', choices=PHASES, required=True)
        if mode == 'start':
            cmd.add_argument('--budget-seconds', type=int, required=True)
    a = parser.parse_args()
    run = a.run.resolve()
    need(run.parent == ROOT / 'runs', 'Use a private run directory')
    if a.mode == 'prepare':
        build(run)
        write(run / 'plan.json', plan(run))
        print(sha(run / 'plan.json'))
    elif a.mode == 'check':
        need(unused(run), 'Used directory')
        validate(run, a.plan_sha256)
        print('Unused plan verified')
    elif a.mode == 'start':
        start(run, a.plan_sha256, a.budget_seconds)
    else:
        child(run, a.phase, a.plan_sha256)


if __name__ == '__main__':
    main()
