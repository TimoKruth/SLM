"""Verify progress after a stopped position comparison without grading any output."""

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime

from .overnight_evidence import ROOT, require

PLAN = '2edc6407c92d492375cb54b635804db6f84c522c7eca35bc4de0be723d4cee1a'
REPORT = ROOT / 'reports/position-2026-12-31/incomplete.json'


def check(d, rows):
    require(
        d['status'] == 'stopped'
        and d['stop'] is True
        and d['graded'] is False
        and d['plan_sha256'] == PLAN
        and d['inputs'] == 292,
        'Wrong campaign',
    )
    require(re.fullmatch('[a-f0-9]{64}', d['inventory_sha256']), 'Invalid inventory')
    start, deadline, end = [datetime.fromisoformat(d[k]) for k in ('started', 'deadline', 'closed')]
    require(
        d['started'] == '2026-12-31T18:19:51.839+01:00'
        and start.utcoffset() == deadline.utcoffset() == end.utcoffset()
        and (deadline - start).total_seconds() == 3300
        and deadline <= datetime.fromisoformat('2026-12-31T19:25:00+01:00')
        and 0 <= (end - deadline).total_seconds() <= 5
        and d['reason'] == 'Hard deadline',
        'Invalid budget',
    )
    studies = [r for r in rows if r['id'] == 'answer-position']
    require(len(studies) == 1, 'Expected one position registration')
    row = studies[0]
    require(
        row['origin'] == 'prospective'
        and row['status'] == 'interrupted'
        and row['runs'] == ['position-2026-12-31']
        and row['when'] == f'{start:%Y-%m-%d %H:%M:%S}–{end:%H:%M:%S}'
        and {'reports/position-2026-12-31/' + n for n in ('incomplete.json', 'REPORT.md', 'PROTOCOL.md')}
        <= set(row['evidence']),
        'Position registration mismatch',
    )
    require(
        d['fits'] == 32
        and d['steps'] == 32 * 384
        and set(d['prompts']) == {'authors', 'neighbors'}
        and d['prompts']['authors'] == 1152
        and d['prompts']['neighbors'] == 576
        and d['outputs'] == 16 * sum(d['prompts'].values()),
        'Invalid saved counts',
    )
    require(
        set(d['power']) <= {'run', 'rest', 'pace'}
        and all(type(n) is int and n > 0 for n in d['power'].values())
        and d['power'].get('run', 0) > 0
        and d['power'].get('rest', 0) > 0
        and all(0 <= d['minimum_charge'] <= d[key] <= 100 for key in ('initial_charge', 'last_charge')),
        'Bad power records',
    )


def count_batches(journal, names):
    """Validate the saved batch structure only. Never decode, compare or score answers."""
    count = 0
    with journal.open('rb') as f:
        for line in f:
            require(line.endswith(b'\n'), 'Unfinished batch')
            batch = json.loads(line)
            require(
                batch['offset'] == count
                and set(batch['ids']) == set(names)
                and all(
                    isinstance(v, list) and len(v) == 8 and all(isinstance(x, list) for x in v)
                    for v in batch['ids'].values()
                ),
                'Invalid batch inventory',
            )
            count += 8
    return count


def local():
    from benchmark_eval.storage import sha
    from fastcycle import cpu_reserve
    from fastcycle import study_position as study
    from fastcycle.run import verify
    from tools.screen_report import read, timestamp

    run = study.RUN
    state = read(run / 'status.json')
    auth = read(run / 'authorization.json')
    digest = PLAN
    require(
        state['status'] == 'stopped'
        and state['completed'] == []
        and state['phase'] == 'position'
        and state['error'] == 'Hard deadline'
        and auth['explicit_start'] is True
        and (run / 'STOP').is_file()
        and state['deadline'] == auth['deadline']
        and auth['plan_sha256'] == digest
        and auth['budget_seconds'] == 3300
        and auth['automatic_retry'] is False,
        'Expected a closed single attempt',
    )
    plan = verify(study, run, digest)
    fits = read(run / 'results.json')['fits']
    require(set(fits) == set(study.ARMS), 'Missing fit')
    files = [
        run / name
        for name in (
            'authorization.json',
            'status.json',
            'results.json',
            'progress.json',
            'battery.jsonl',
            'signs.npy',
            'STOP',
        )
    ]
    total = 0
    for name in study.ARMS:
        path = run / name
        log = path / 'steps.jsonl'
        files.extend([log, path / 'adapter.safetensors'])
        require(
            sha(path / 'adapter.safetensors') == fits[name]['weights'] and sha(log) == fits[name]['steps'],
            'Changed fit',
        )
        steps = [json.loads(line)['step'] for line in log.read_bytes().splitlines()]
        require(steps == list(range(1, 385)), 'Bad step inventory')
        total += len(steps)
    counts = {}
    for key in study.SETS:
        journal = run / key / 'answers.jsonl'
        files.extend([journal, run / key / 'a.npy', run / key / 'b.npy'])
        counts[key] = count_batches(journal, study.names(key))
    last = read(run / 'progress.json')
    require(
        last['arm'] == 'neighbors'
        and last['completed'] == counts['neighbors']
        and last['total'] == 1152
        and last['stage'] == 'probe',
        'Progress mismatch',
    )
    rows = [json.loads(line) for line in (run / 'battery.jsonl').read_bytes().splitlines()]
    resting = True
    previous = auth['start']
    require(rows and rows[0]['state'] == 'run' and rows[-1]['state'] == 'rest', 'Unexpected power history')
    for row in rows:
        require(
            previous <= row['at'] <= auth['deadline']
            and -5 <= row['at'] - row['ts'] <= 46
            and 0 <= row['percent'] <= 100
            and cpu_reserve.action(row, resting) == row['state'],
            'Invalid pacing',
        )
        previous = row['at']
        resting = row['state'] == 'rest'
    inventory = {str(p.relative_to(run)): sha(p) for p in files}
    return dict(
        inventory_sha256=hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest(),
        reason=state['error'],
        status=state['status'],
        stop=True,
        graded=False,
        plan_sha256=digest,
        inputs=len(plan['inputs']),
        started=timestamp(auth['start']),
        deadline=timestamp(auth['deadline']),
        closed=timestamp(state['heartbeat']),
        fits=len(fits),
        steps=total,
        prompts=counts,
        outputs=16 * sum(counts.values()),
        power=Counter(row['state'] for row in rows),
        initial_charge=rows[0]['percent'],
        last_charge=rows[-1]['percent'],
        minimum_charge=min(r['percent'] for r in rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--replay', action='store_true')
    mode.add_argument('--collect', action='store_true')
    args = parser.parse_args()
    if args.collect:
        result = local()
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
        return
    verify(args.replay)


def verify(replay):
    record = json.loads(REPORT.read_bytes())
    check(record, json.loads((ROOT / 'research/experiments.json').read_bytes()))
    if replay:
        require(local() == record, 'Receipt mismatch')
    print('Verified stopped position run progress only. No quality result.')


if __name__ == '__main__':
    main()
