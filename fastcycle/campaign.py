"""Single-phase entry point for locally installed fastcycle study_* modules."""

import argparse
import importlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil

from benchmark_eval.backends import stop_process
from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import markers, write, write_text
from screening.prepare import need
from slm_perf.gpu_lease import GPULease
from tools.screen_report import read

from .admission import admission, check
from .run import audit, child, monitor, prepare, verify


def load_study(name):
    need(re.fullmatch(r'study_[a-z][a-z0-9_]*', name), 'Invalid study module')
    path = ROOT / 'fastcycle' / (name + '.py')
    need(path.is_file() and not path.is_symlink(), 'Unknown study')
    return importlib.import_module('fastcycle.' + name)


def start(study, run, digest, budget):
    (phase,) = study.RECIPE['phases']
    need(budget == study.RECIPE['seconds'], 'Invalid budget')
    need(not markers(run) and not (run / 'authorization.json').exists(), 'Used campaign')
    with GPULease() as lease:
        start, mono = time.time(), time.monotonic()
        servers = admission()
        available = psutil.virtual_memory().available
        need(available >= 12 * 2**30, 'Insufficient memory')
        auth = dict(
            start=start,
            deadline=start + budget,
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
        need(not markers(run) and not (run / 'performance').exists(), 'Used campaign')
        with (run / 'authorization.json').open('x') as out:
            json.dump(auth, out)
            out.flush()
            os.fsync(out.fileno())

        def emit(status, **details):
            complete = status == 'completed'
            write(
                run / 'status.json',
                dict(
                    status=status,
                    phase='finished' if complete else phase,
                    completed=[phase] if complete else [],
                    heartbeat=time.time(),
                    deadline=auth['deadline'],
                    **details,
                ),
            )

        def interrupt(sig, frame):
            raise InterruptedError(str(sig))

        old = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM)}
        caffeine = None
        try:
            emit('running')
            caffeine = subprocess.Popen(['/usr/bin/caffeinate', '-i', '-w', str(os.getpid())])
            command = [
                sys.executable,
                '-m',
                'fastcycle.campaign',
                '--study',
                study.__name__.split('.')[-1],
                'child',
                '--run',
                str(run),
                '--plan-sha256',
                digest,
            ]
            with (run / (phase + '.log')).open('x') as log:
                p = subprocess.Popen(
                    command,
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
            verify(study, run, digest)
            check(run, auth)
            emit('completed')
        except BaseException as exc:
            write_text(run / 'STOP', 'Closed attempt. No retries.\n')
            emit('stopped', error=str(exc))
            raise
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)
            if caffeine is not None and caffeine.poll() is None:
                caffeine.terminate()
                caffeine.wait(timeout=5)
    return read(run / 'status.json')


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('mode', choices=['prepare', 'start', 'audit', 'child'])
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--plan-sha256')
    parser.add_argument('--budget-seconds', type=int)
    parser.add_argument('--study', required=True)
    args = parser.parse_args()
    study = load_study(args.study)
    run = args.run.resolve()
    digest = args.plan_sha256
    need(run.parent == ROOT / 'runs' and (args.mode == 'prepare' or digest), 'Invalid run or digest')
    if args.mode == 'prepare':
        result = prepare(study, run)
    elif args.mode == 'start':
        result = start(study, run, digest, args.budget_seconds)
    elif args.mode == 'child':
        return child(study, run, digest, study.RECIPE['phases'][0])
    else:
        result = audit(study, run, digest)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
