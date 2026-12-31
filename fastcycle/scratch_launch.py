"""Wait without holding the GPU. Admit at most one child within both original clocks."""

import argparse
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import ExitStack

import psutil

from benchmark_eval.backends import stop_process
from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import markers, sha, write, write_text
from screening.prepare import need
from slm.artifacts import resolve_model, validate_weights
from slm_perf.gpu_lease import GPUBusy, GPULease
from tools.screen_report import read

from . import study_scratch as study
from .admission import admission, check
from .power_budget import action, blockers, sample
from .run import inputs, monitor, verify
from .study_scratch import END, PHASE, RESERVE, RUN
from .supervised import process_guard


def remaining(auth):
    return min(END - time.time(), auth['end_monotonic'] - time.monotonic())


def unused():
    need(
        not markers(RUN)
        and not any(
            (RUN / name).exists()
            for name in ('authorization.json', 'performance', 'model', 'queue.json', 'scratch.log')
        ),
        'Used attempt',
    )


def freeze():
    unused()
    need(not (RUN / 'plan.json').exists(), 'Plan already frozen')
    plan = dict(
        module=study.__name__,
        recipe=study.RECIPE,
        inputs=inputs(study, RUN),
        coverage=read(RUN / 'coverage.json'),
    )
    write(RUN / 'plan.json', plan)
    digest = sha(RUN / 'plan.json')
    verify(study, RUN, digest)
    print(digest)


def emit(auth, status, phase, **details):
    write(
        RUN / 'status.json',
        dict(
            status=status, phase=phase, heartbeat=time.time(), deadline=END, parent=auth['parent'], **details
        ),
    )


def supervise(auth, lease):
    digest = auth['plan_sha256']
    verify(study, RUN, digest)
    check(RUN, auth)
    need(
        remaining(auth) > RESERVE + 60 and action(sample(time.time()), starting=True) == 'run',
        'Admission changed',
    )
    auth.update(
        start=time.time(), available_bytes=psutil.virtual_memory().available, idle_ollama_servers=admission()
    )
    need(
        auth['available_bytes'] >= 12 * 2**30 and shutil.disk_usage(RUN).free > 12 * 2**30,
        'Insufficient resources',
    )
    with (RUN / 'authorization.json').open('x') as out:
        json.dump(auth, out)
        out.flush()
        os.fsync(out.fileno())
    cmd = [
        sys.executable,
        '-m',
        'fastcycle.supervised',
        '--study',
        'study_scratch',
        'child',
        '--run',
        str(RUN),
        '--plan-sha256',
        digest,
    ]
    emit(auth, 'running', PHASE)
    with (RUN / 'scratch.log').open('x') as log:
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
                check(RUN, auth)
                row = sample(time.time())
                need(action(row) != 'stop', 'Battery safety stop')
                need(remaining(auth) > 10, 'Shutdown reserve')
                details = {}
                if (RUN / 'progress.json').is_file():
                    progress = read(RUN / 'progress.json')
                    details['progress'] = {
                        k: progress[k]
                        for k in ('phase', 'step', 'tokens', 'loss', 'elapsed')
                        if k in progress
                    }
                    details['worker_heartbeat'] = progress['heartbeat']
                emit(auth, 'running', PHASE, worker=proc.pid, battery=row, **details)
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
            need(proc.returncode == 0, 'Training worker failed')
        finally:
            if proc.poll() is None:
                stop_process(proc)
    monitor(RUN, PHASE, study.worker(PHASE))
    need(validate_weights(resolve_model(RUN)) == study.RECIPE['parameters'], 'Incomplete weights')
    verify(study, RUN, digest)
    check(RUN, auth)
    emit(auth, 'completed', 'finished', completed=[PHASE], result=read(RUN / 'results.json'))


def start(digest):
    unused()
    verify(study, RUN, digest)
    now, mono = time.time(), time.monotonic()
    need(now < END - RESERVE - 120, 'Window closed')
    auth = dict(
        queued=now,
        deadline=END,
        end_monotonic=mono + (END - now),
        parent=os.getpid(),
        plan_sha256=digest,
        explicit_start=True,
        automatic_retry=False,
        budget_seconds=END - now,
    )
    with (RUN / 'queue.json').open('x') as f:
        json.dump(auth, f)
        f.flush()
        os.fsync(f.fileno())

    def interrupt(sig, frame):
        raise InterruptedError(str(sig))

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupt)
    try:
        with (RUN / 'waiting.jsonl').open('x', buffering=1) as journal:
            while remaining(auth) > RESERVE + 120:
                need(not (RUN / 'STOP').exists(), 'STOP requested')
                row = None
                with ExitStack() as stack:
                    try:
                        row = sample(time.time())
                        hard, soft = blockers(row)
                        reasons = hard + soft
                        if action(row, starting=True) == 'run':
                            admission()
                            need(psutil.virtual_memory().available >= 12 * 2**30, 'Insufficient memory')
                            lease = stack.enter_context(GPULease())
                    except (ValueError, GPUBusy, sqlite3.Error) as error:
                        reasons = [str(error)]
                    if not reasons:
                        return supervise(auth, lease)
                emit(auth, 'waiting', 'admission', battery=row, blockers=reasons)
                journal.write(json.dumps(dict(at=time.time(), battery=row, blockers=reasons)) + '\n')
                time.sleep(10)
        write_text(RUN / 'STOP', 'Window elapsed without admission. No restart.\n')
        emit(auth, 'unstarted', 'closed')
    except BaseException as exc:
        write_text(RUN / 'STOP', 'Closed attempt. No retries.\n')
        emit(auth, 'stopped', 'closed', error=str(exc))
        raise


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--freeze', action='store_true')
    mode.add_argument('--start', metavar='PLAN_SHA256')
    args = parser.parse_args()
    with process_guard():
        if args.freeze:
            freeze()
        else:
            start(args.start)
