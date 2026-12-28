"""Explicit, budgeted evaluation with persistent inference and durable partial results."""

import argparse
import hashlib
import json
import os
import signal
import sqlite3
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import psutil

from slm_perf.__main__ import active_jobs
from slm_perf.gpu_lease import GPULease

from .backends import SLM, Ollama, stop_process
from .prepare import verify_plan
from .results import compact, report, score_response
from .results import summarize as summarize
from .settings import Settings
from .storage import markers, read_plan, sha, write, write_text
from .tasks import legacy_scorer


def admission():
    if 'AC Power' not in subprocess.check_output(['pmset', '-g', 'batt'], text=True, timeout=3):
        raise RuntimeError('Mains power required')
    database = Path.home() / 'Library/Application Support/PowerWatch/data/powerwatch.sqlite3'
    with sqlite3.connect(database.as_uri() + '?mode=ro', uri=True, timeout=1) as db:
        db.execute('PRAGMA query_only=ON')
        last = db.execute('SELECT ts FROM samples ORDER BY ts DESC LIMIT 1').fetchone()
    if not last or not -5 <= time.time() - last[0] <= 90:
        raise RuntimeError('Fresh PowerWatch data required')
    if active_jobs():
        raise RuntimeError('Another supported GPU workload is active')
    for p in psutil.process_iter(['name', 'cmdline']):
        try:
            if 'ollama' in (p.info['name'] or '').lower() and any(
                x in {'serve', 'runner'} for x in p.info['cmdline'] or []
            ):
                raise RuntimeError('Another Ollama server/runner is active')
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass


def execute(run, plan_hash, budget_seconds):
    run = Path(run).resolve()
    if type(budget_seconds) is not int or not 0 < budget_seconds < 365 * 86400:
        raise ValueError('Explicit positive wall budget required (less than one year)')
    if not isinstance(plan_hash, str) or not plan_hash:
        raise ValueError('Explicit plan hash required')
    plan, _ = read_plan(run, plan_hash)
    if markers(run):
        raise ValueError('Existing or stopped run; prepare a new plan, no implicit restart/reset')
    if plan.get('version') != 2:
        raise ValueError('Prepare a new version 2 plan before starting')
    settings = Settings(**plan['settings'])
    admission()
    required = (24 if settings.backend == 'ollama' else 8) * 1024**3
    if psutil.virtual_memory().available < required:
        raise RuntimeError('Insufficient available memory before model loading')
    status = dict(
        status='running',
        phase='preflight',
        started=datetime.now().astimezone().isoformat(),
        deadline=datetime.fromtimestamp(time.time() + budget_seconds).astimezone().isoformat(),
        completed_tasks=0,
        total_tasks=plan['tasks'],
        pid=os.getpid(),
    )
    end = time.monotonic() + budget_seconds
    wall_end = datetime.fromisoformat(status['deadline']).timestamp()
    task_end = [end]
    task_wall_end = [wall_end]
    stopped = threading.Event()
    done = threading.Event()
    errors = []
    cleanup_errors = []
    failure = None
    results = []
    journal = hashlib.sha256()
    backend = None
    caffeine = None
    thread = None
    close_lock = threading.Lock()
    status_lock = threading.Lock()

    def close():
        with close_lock:
            if backend is not None:
                backend.close()

    def emit(**values):
        with status_lock:
            status.update(values, heartbeat=datetime.now().astimezone().isoformat())
            write(run / 'status.json', status)

    def check():
        if stopped.is_set() or os.path.lexists(run / 'STOP'):
            raise RuntimeError(errors[0] if errors else 'User stop/signal')
        if time.monotonic() >= min(end, task_end[0]) or time.time() >= min(wall_end, task_wall_end[0]):
            raise TimeoutError('Task or total wall budget exhausted')

    def guard():
        next_power = 0
        next_heartbeat = time.monotonic() + 30
        while not done.wait(0.25):
            try:
                check()
                if backend is not None:
                    getattr(backend, 'observe', lambda: None)()
                if time.monotonic() >= next_heartbeat:
                    emit()
                    next_heartbeat = time.monotonic() + 30
                if time.monotonic() >= next_power:
                    if 'AC Power' not in subprocess.check_output(
                        ['pmset', '-g', 'batt'], text=True, timeout=3
                    ):
                        raise RuntimeError('Mains power lost')
                    next_power = time.monotonic() + 5
            except Exception as exc:
                errors.append(str(exc))
                stopped.set()
                try:
                    close()
                except Exception as cleanup:
                    cleanup_errors.append('Backend cancellation: ' + str(cleanup))
                return

    with GPULease() as lease:
        # Recheck inside the lease: a previous contender may have completed while
        # this process was waiting for admission. A run is always one-shot.
        if markers(run):
            raise ValueError('Existing or stopped run; prepare a new plan, no implicit restart/reset')
        admission()
        read_plan(run, plan_hash)
        if markers(run):
            raise ValueError('Existing or stopped run; prepare a new plan, no implicit restart/reset')
        old_signals = {
            sig: signal.signal(sig, lambda *_: stopped.set()) for sig in [signal.SIGTERM, signal.SIGINT]
        }
        try:
            emit()
            caffeine = subprocess.Popen(
                ['/usr/bin/caffeinate', '-i', '-w', str(status['pid'])],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            write(
                run / 'AUTHORIZATION.json',
                dict(
                    explicit_start=True,
                    plan_sha256=plan_hash,
                    budget_seconds=budget_seconds,
                    authorized_at=status['started'],
                    deadline=status['deadline'],
                    no_automatic_retry=True,
                ),
            )
            thread = threading.Thread(target=guard, daemon=True)
            thread.start()
            tasks = verify_plan(plan, check=check)
            for path, digest in plan.get('model_blobs', {}).items():
                check()
                if sha(path, check=check) != digest:
                    raise ValueError('Frozen model blob mismatch: ' + path)
            check()
            read_plan(run, plan_hash)
            admission()
            if psutil.virtual_memory().available < required:
                raise RuntimeError('Insufficient available memory before model loading')
            scorer = legacy_scorer() if any(t['kind'] == 'legacy_proxy' for t in tasks) else None
            write(
                run / 'RUN_CONDITIONS.json',
                dict(
                    time=status['started'],
                    available_ram=psutil.virtual_memory().available,
                    monitoring='light',
                    power=subprocess.check_output(['pmset', '-g', 'custom'], text=True, timeout=3),
                ),
            )
            backend = (Ollama if settings.backend == 'ollama' else SLM)(plan, run, lease)
            backend.plan_hash = plan_hash
            check()
            backend.start()
            check()
            emit(phase='evaluation')
            with open(
                run / 'responses.jsonl', 'xb', opener=lambda path, flags: os.open(path, flags, 0o600)
            ) as output:
                for i, task in enumerate(tasks):
                    check()
                    task_end[0] = min(end, time.monotonic() + settings.task_seconds)
                    task_wall_end[0] = min(wall_end, time.time() + settings.task_seconds)
                    start = time.monotonic()
                    response = backend.generate(task)
                    check()  # Never score a cancelled/incomplete response.
                    task_end[0] = end  # Grading/persistence use only the total budget.
                    task_wall_end[0] = wall_end
                    metric = score_response(task, response, scorer)
                    result = dict(
                        index=i,
                        id=task['id'],
                        source=task['source'],
                        wall_seconds=time.monotonic() - start,
                        grade=metric,
                        **response,
                    )
                    line = (json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n').encode()
                    output.write(line)
                    output.flush()
                    os.fsync(output.fileno())
                    # Keep only report fields. Long answers and reasoning stay on disk.
                    journal.update(line)
                    results.append(compact(result))
                    del result, response, line
                    emit(completed_tasks=len(results))
            task_end[0] = end
            close()
            check()
            # Check code/data again; model blobs were fully verified before admission to inference.
            read_plan(run, plan_hash)
            if sha(run / 'responses.jsonl', check=check) != journal.hexdigest():
                raise ValueError('Response journal changed during evaluation')
            for path, digest in plan['inputs'].items():
                check()
                if sha(path, check=check) != digest:
                    raise ValueError('Input changed during evaluation: ' + path)
        except BaseException as exc:
            failure = exc
        finally:
            done.set()
            try:
                for name, cleanup in [
                    ('backend', close),
                    ('watchdog', lambda: thread.join(timeout=10) if thread is not None else None),
                    ('caffeinate', lambda: stop_process(caffeine)),
                ]:
                    try:
                        cleanup()
                    except Exception as exc:
                        cleanup_errors.append(name + ': ' + str(exc))
                if thread is not None and thread.is_alive():
                    cleanup_errors.append('Watchdog did not exit')
                if failure is None:
                    try:
                        check()
                    except BaseException as exc:
                        failure = exc
                if cleanup_errors and failure is None:
                    failure = RuntimeError('; '.join(cleanup_errors))
                if failure is None:
                    try:
                        summary = report(run, plan, results, 'completed', plan_hash, journal.hexdigest())
                        check()
                        emit(
                            status='completed',
                            phase='finished',
                            generation_coverage_complete=summary['generation_coverage_complete'],
                        )
                    except BaseException as exc:
                        failure = exc
                if failure is not None:
                    message = errors[0] if errors else str(failure) or type(failure).__name__
                    # Attempt every output independently, preserving the original
                    # error even when the disk fails during terminal reporting.
                    for name, save in [
                        (
                            'STOP',
                            lambda: write_text(
                                run / 'STOP', message + '\nNo automatic retry or budget reset.\n'
                            ),
                        ),
                        (
                            'status',
                            lambda: emit(
                                status='paused',
                                phase='finished',
                                error=message,
                                cleanup_errors=cleanup_errors,
                            ),
                        ),
                        (
                            'partial report',
                            lambda: report(
                                run, plan, results, 'incomplete', plan_hash, journal.hexdigest(), message
                            ),
                        ),
                    ]:
                        try:
                            save()
                        except Exception as exc:
                            failure.add_note(name + ' failed: ' + str(exc))
            finally:
                for sig, handler in old_signals.items():
                    signal.signal(sig, handler)
        if failure is not None:
            raise failure.with_traceback(failure.__traceback__)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--run', required=True)
    p.add_argument('--start', action='store_true')
    p.add_argument('--plan-sha256')
    p.add_argument('--budget-seconds', type=int)
    args = p.parse_args()
    if not args.start or not args.plan_sha256 or args.budget_seconds is None:
        p.error(
            'Explicit --start, --plan-sha256 and --budget-seconds required; use benchmark_eval.prepare for CPU-only planning'
        )
    if '_slm_perf' not in globals():
        p.error('Use benchmark_eval.launch for monitored evaluation')
    execute(args.run, args.plan_sha256, args.budget_seconds)


if __name__ == '__main__':
    main()
