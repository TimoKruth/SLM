"""Prepare, supervise or audit the one-pass synthetic arithmetic experiment."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from benchmark_eval.audit import audit as audit_run
from benchmark_eval.backends import stop_process
from benchmark_eval.prepare import ROOT, prepare, verify_plan
from benchmark_eval.runner import admission
from benchmark_eval.settings import Settings
from benchmark_eval.storage import markers, read_plan, sha, write, write_text
from screening.launch import check
from screening.prepare import CHECKPOINT, CHECKPOINT_SHA256, DATA, MODEL, need, original_inputs, verify_inputs
from slm_perf.gpu_lease import GPULease
from tools.screen_report import pairs, read, resources, timestamp

from .suite import LIMIT, SEED, controls, suite, summarize

CAP = 600
ARMS = ('base', 'A', 'B', 'E')
PROFILE = Settings(
    backend='slm', context_tokens=1024, max_output_tokens=LIMIT, min_output_tokens=LIMIT, task_seconds=15
).to_dict()
PROTOCOL = ROOT / 'reports/arithmetic-2026-12-29/PROTOCOL.md'
EVIDENCE = ROOT / 'reports/wording-2026-12-29/aggregate.json'


def checkpoints():
    prior = read(EVIDENCE)['arms']
    result = {'base': (CHECKPOINT, CHECKPOINT_SHA256)}
    for arm in ARMS[1:]:
        parent = 'wording-2026-12-29-final' if arm == 'E' else 'screen-2026-12-29'
        path = ROOT / 'runs' / parent / arm / 'checkpoint-0001000/model.safetensors'
        result[arm] = (path, prior[arm]['training']['weights_sha256'])
    return result


def code():
    files = [
        *sorted((ROOT / 'arithmetic').glob('*.py')),
        PROTOCOL,
        EVIDENCE,
        ROOT / 'tools/screen_report.py',
        ROOT / 'screening/launch.py',
        ROOT / 'screening/prepare.py',
        ROOT / 'prompt_study/study.py',
        ROOT / 'tools/inspect_math_targets.py',
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def isolation(tasks):
    """Check exact question bodies and full prompts, without fitting to corpus statistics."""
    prompts = {t['prompt'] for t in tasks}
    bodies = {p.split('\n\n')[1] for p in prompts}
    checked = 0
    with (DATA / 'records.jsonl').open() as records:
        for line in records:
            row = json.loads(line)
            if row['split'] != 'train':
                continue
            checked += 1
            text = row['prompt'].strip()
            need(
                text not in prompts and text not in bodies and not bodies.intersection(text.split('\n\n')),
                'Training question overlap',
            )
    need(checked == 2343583, 'Training inventory changed')
    return checked


def build(run):
    verify_inputs(original_inputs())
    tasks = suite()
    checked = isolation(tasks)
    run.mkdir(mode=0o700, exist_ok=False)
    write(run / 'suite.json', tasks)
    write(run / 'settings.json', PROFILE)
    plans = {}
    for arm, (path, expected) in checkpoints().items():
        need(sha(path) == expected, 'Wrong checkpoint')
        info = prepare(
            run / 'settings.json',
            run / 'suite.json',
            run / arm,
            model_dir=path.parent.parent,
            checkpoint=path,
        )
        need(info['supported'] == 512 and info['output_reduced'] == 0, 'Incomplete contexts')
        plans[arm] = info['plan_sha256']
    index = dict(
        code=code(),
        seed=SEED,
        training_questions_checked=checked,
        exact_matches=0,
        plans=plans,
        models=list(ARMS),
        budget_seconds=CAP,
        suite_sha256=sha(run / 'suite.json'),
        questions_per_model=len(tasks),
        controls=controls(),
        profile=PROFILE,
    )
    write(run / 'plan.json', index)
    digest = sha(run / 'plan.json')
    validate(run, digest, unused=True)
    return dict(plan_sha256=digest, **index)


def validate(run, digest, unused=False):
    index, _ = read_plan(run, digest)
    need(
        index['training_questions_checked'] == 2343583
        and index['exact_matches'] == 0
        and index['questions_per_model'] == 512
        and set(index['plans']) == set(ARMS),
        'Inventory drift',
    )
    need(index['code'] == code() and index['seed'] == SEED and index['controls'] == controls(), 'Study drift')
    need(
        index['models'] == list(ARMS) and index['budget_seconds'] == CAP and index['profile'] == PROFILE,
        'Design drift',
    )
    need(
        sha(run / 'suite.json') == index['suite_sha256'] and read(run / 'suite.json') == suite(),
        'Suite drift',
    )
    verify_inputs(original_inputs())
    if unused:
        need(not markers(run), 'Attempt already used')
    for arm, (path, expected) in checkpoints().items():
        folder = run / arm
        plan, _ = read_plan(folder, index['plans'][arm])
        need(plan['checkpoint'] == str(path) and plan['inputs'][str(path)] == expected, 'Model mismatch')
        need(plan['suite'] == str(run / 'suite.json') and plan['settings'] == PROFILE, 'Plan mismatch')
        need(
            plan['inputs'][str(path.parent.parent / 'tokenizer.json')] == sha(MODEL / 'tokenizer.json'),
            'Tokenizer mismatch',
        )
        verify_plan(plan)
        if unused:
            need(not markers(folder) and not (folder / 'performance').exists(), 'Used child plan')
    return index


def phase(run, arm, digest, auth, lease):
    folder = run / arm
    check(run, auth)
    remaining = int(min(auth['deadline'] - time.time(), auth['end_monotonic'] - time.monotonic())) - 3
    need(remaining > 0, 'Insufficient remaining budget')
    args = [
        sys.executable,
        '-m',
        'benchmark_eval.launch',
        '--start',
        '--run',
        str(folder),
        '--plan-sha256',
        digest,
        '--budget-seconds',
        str(remaining),
    ]
    with (folder / 'launcher.log').open('x') as log:
        proc = subprocess.Popen(
            args,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            **lease.child_options(),
        )
        try:
            while proc.poll() is None:
                check(run, auth)
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
            need(proc.returncode == 0, arm + ' failed')
        finally:
            if proc.poll() is None:
                stop_process(proc)
    check(run, auth)
    need(read(folder / 'status.json')['generation_coverage_complete'] is True, 'Incomplete evaluation')


def start(run, digest, budget):
    need(budget == CAP, 'Unexpected budget')
    with GPULease() as lease:
        start = time.time()
        admission()
        auth = dict(
            start=start,
            deadline=start + budget,
            end_monotonic=time.monotonic() + budget,
            plan_sha256=digest,
            budget_seconds=budget,
            explicit_start=True,
            automatic_retry=False,
        )
        index = validate(run, digest, unused=True)
        check(run, auth)
        with (run / 'AUTHORIZATION.json').open('x') as f:
            json.dump(auth, f)
            f.flush()
            os.fsync(f.fileno())
        state = dict(status='running', completed=[], deadline=auth['deadline'])

        def emit(**kw):
            state.update(kw, heartbeat=time.time())
            write(run / 'status.json', state)

        def interrupt(signum, frame):
            raise InterruptedError('Signal ' + str(signum))

        handlers = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            for arm in ARMS:
                emit(phase=arm)
                phase(run, arm, index['plans'][arm], auth, lease)
                state['completed'].append(arm)
            check(run, auth)
            emit(status='completed', phase='finished')
        except BaseException as exc:
            write_text(run / 'STOP', 'Closed attempt. No automatic retry.\n')
            emit(status='stopped', error=str(exc))
            raise
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


def audit(run, digest):
    index = validate(run, digest)
    state = read(run / 'status.json')
    auth = read(run / 'AUTHORIZATION.json')
    need(
        state['status'] == 'completed' and state['completed'] == list(ARMS) and not (run / 'STOP').exists(),
        'Incomplete attempt',
    )
    start, finish = auth['start'], state['heartbeat']
    need(
        auth['plan_sha256'] == digest
        and auth['explicit_start'] is True
        and auth['automatic_retry'] is False
        and auth['budget_seconds'] == CAP
        and start < finish <= state['deadline'] == auth['deadline'] == start + CAP,
        'Authorization mismatch',
    )
    arms = {}
    results = {}
    previous = start
    for arm in ARMS:
        folder = run / arm
        verified = audit_run(folder, index['plans'][arm])
        need(
            verified['generation_coverage_complete'] and verified['verified_responses'] == 512,
            'Missing answers',
        )
        status = read(folder / 'status.json')
        s, e = [datetime.fromisoformat(status[k]).timestamp() for k in ('started', 'heartbeat')]
        need(
            previous <= s < e <= finish
            and e <= datetime.fromisoformat(status['deadline']).timestamp() <= auth['deadline'],
            'Phase timing mismatch',
        )
        previous = e
        (timing_path,) = (folder / 'performance').glob('*/timings.json')
        timing = read(timing_path)
        need(
            timing['mode'] == 'light'
            and timing['status'] == 'completed'
            and not timing['errors']
            and timing['metadata']['module'] == 'benchmark_eval.runner'
            and index['plans'][arm] in timing['metadata']['arguments'],
            'Monitoring incomplete',
        )
        journal = (folder / 'responses.jsonl').read_bytes()
        checksum = hashlib.sha256(journal).hexdigest()
        need(checksum == read(folder / 'summary.json')['responses_sha256'], 'Journal changed')
        rows = [json.loads(line) for line in journal.splitlines()]
        for row in rows:
            need(
                row['allocation'] == Settings(**PROFILE).allocation(row['actual_prompt_tokens']),
                'Token allocation mismatch',
            )
        metrics, outcomes = summarize(rows)
        arms[arm] = dict(
            **metrics,
            seconds=round(e - s, 3),
            journal_sha256=checksum,
            weights_sha256=checkpoints()[arm][1],
            available_gib=round(read(folder / 'RUN_CONDITIONS.json')['available_ram'] / 2**30, 2),
        )
        results[arm] = list(outcomes.values())
    comparisons = {arm: pairs(results[arm], results['E']) for arm in ARMS[:-1]}
    return dict(
        plan_sha256=digest,
        started=timestamp(start),
        finished=timestamp(finish),
        seconds=round(finish - start, 3),
        powerwatch=resources(start, finish),
        controls=index['controls'],
        arms=arms,
        paired_E_vs=comparisons,
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_subparsers(dest='mode', required=True)
    for mode in ('prepare', 'check', 'start', 'audit'):
        cmd = modes.add_parser(mode, allow_abbrev=False)
        cmd.add_argument('--run', type=Path, required=True)
        if mode != 'prepare':
            cmd.add_argument('--plan-sha256', required=True)
        if mode == 'start':
            cmd.add_argument('--budget-seconds', type=int, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    need(run.parent == ROOT / 'runs', 'Use a private run directory')
    if args.mode == 'prepare':
        result = build(run)
    elif args.mode == 'check':
        validate(run, args.plan_sha256, unused=True)
        result = dict(verified=True, unused=True)
    elif args.mode == 'start':
        start(run, args.plan_sha256, args.budget_seconds)
        result = read(run / 'status.json')
    else:
        result = audit(run, args.plan_sha256)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
