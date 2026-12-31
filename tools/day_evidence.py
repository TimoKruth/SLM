"""Portable checks and inference-free local replay for the December 31 CPU studies."""

import argparse
import json
import math
import subprocess
import sys
from datetime import datetime

from .acquisition_evidence import HALF, check_pair, check_scores
from .overnight_evidence import ROOT, check_pairs, require

PLANS = {
    'capped': (
        'lexical',
        'capped',
        'lexical',
        1200,
        '18:30',
        '987ceaec3b2d3b52790a256821a85326c409fe030a2a31135b41d8c3b4556c0f',
    ),
    'day': (
        'binding-cpu',
        'binding-cpu',
        'binding',
        10800,
        '19:25',
        '59e952803af9a877c95f1394a9939480f8a109d519c4df05e8ffdbf0ccf739f7',
    ),
}
KINDS = ('mixed', 'typed', 'typed-extra', 'mixed-extra')


def check_budget(data, study):
    _, _, phase, limit, end, plan = PLANS[study]
    start, finish = [datetime.fromisoformat(data[k]) for k in ('started', 'finished')]
    require(
        data['plan_sha256'] == plan
        and start.tzinfo
        and finish.tzinfo
        and abs((finish - start).total_seconds() - data['seconds']) < 0.003
        and finish <= datetime.fromisoformat(f'2026-12-31T{end}:00+01:00')
        and 0 < data['phases'][phase] <= data['seconds'] <= limit,
        'Budget drift',
    )
    watch = data['powerwatch']
    require(watch['samples'] == watch['mains'] > 0 and data['available_gib'] >= 12, 'Admission drift')


def check_choices(group, count):
    arms = {'control', 'lexical', 'half', 'full'}
    totals = group['correct']
    require(
        group['tasks'] == count
        and set(totals) == arms
        and set(group['paired']) == set(group['changed']) == arms - {'control'},
        'Choice inventory',
    )
    rows = group['by_source']
    for row in rows.values():
        require(
            set(row) == arms | {'tasks'}
            and all(type(v) is int and 0 <= v <= row['tasks'] for v in row.values()),
            'Source counts',
        )
    require(sum(r['tasks'] for r in rows.values()) == count, 'Source total')
    for k, n in totals.items():
        require(n == sum(r[k] for r in rows.values()), 'Arm total')
        if k == 'control':
            continue
        p = group['paired'][k]
        check_pairs(p, count, totals['control'], n)
        changed = p['control_only'] + p['candidate_only']
        lo, hi = p['interval_pp']
        require(
            p['baseline'] == totals['control']
            and p['candidate'] == n
            and p['tasks'] == count
            and changed <= group['changed'][k] <= changed + p['both_missed']
            and p['delta_pp'] == round(100 * (n - totals['control']) / count, 3)
            and -100 <= lo <= hi <= 100,
            'Pair drift',
        )


def check_capped(data):
    check_budget(data, 'capped')
    coverage = data['coverage']
    fit = data['fit']
    counts = coverage['by_source']
    require(
        len(counts) == 27
        and max(counts.values()) <= 3500
        and sum(counts.values()) == coverage['training'] == fit['rows'] == 78852
        and coverage['development'] == 723
        and fit['steps'] == 4 * math.ceil(78852 / 64),
        'Exposure drift',
    )
    battery = fit['battery']
    require(
        battery['first'] >= 25
        and 20 < battery['minimum'] <= min(battery['first'], battery['last'])
        and battery['samples'] >= 2
        and len(fit['training_loss']) == 4
        and all(math.isfinite(x) and x >= 0 for x in fit['training_loss'])
        and fit['weight_bytes'] == 8 * (1 << 20)
        and 0 < fit['nonzero'] <= 1 << 20,
        'Invalid CPU fit',
    )
    for key, n in [('all', 723), ('many', 277)]:
        check_choices(data[key], n)
    all_rows, many = data['all'], data['many']
    parent = json.loads((ROOT / 'reports/choice-audit-2026-12-30/pairs.json').read_bytes())['models'][
        'shared'
    ]
    require(len(all_rows['by_source']) == len(parent['strata']), 'Missing parent group')
    for cell in parent['strata']:
        row = all_rows['by_source'][cell['source']]
        require(row['control'] == cell['hits'] and row['tasks'] == cell['n'], 'Changed parent')
        require(
            many['by_source'].get(cell['source']) == (row if cell['choices'] >= 4 else None), 'Subset drift'
        )
    require(
        data['advance']
        is (all_rows['correct']['half'] >= 371 and many['correct']['half'] >= many['correct']['control']),
        'Gate drift',
    )


def check_day(data):
    check_budget(data, 'day')
    battery = data['battery']
    require(
        data['device'] == 'cpu'
        and battery['start'] >= 35
        and 25 < battery['minimum'] <= min(battery['start'], battery['end'])
        and set(battery['states']) <= {'run', 'rest', 'pace'}
        and battery['states']['run'] > 0
        and battery['paced_seconds']
        == 10 * battery['states'].get('rest', 0) + 4 * battery['states'].get('pace', 0),
        'Invalid CPU history',
    )
    cov = data['coverage']
    require(
        cov['updates'] == 6144
        and cov['draws'] == 3072
        and cov['probe'] == 768
        and cov['development'] == 30
        and all(
            cov['halves'][k] == dict(types=HALF, branch_positions=n) for k, n in [('a', 138), ('b', 131)]
        ),
        'Binding coverage',
    )
    models = {f'{kind}-{fold}{i}' for kind in KINDS for fold in 'ab' for i in '12'}
    fits, metrics = data['training'], data['metrics']
    require(set(fits) == set(metrics) == models | {'start'}, 'Missing CPU arm')
    total = 0
    for name, row in metrics.items():
        fit = fits[name]
        require(
            fit['probe']['count'] == 768
            and fit['dev']['count'] == 30
            and 0 <= row['development_facts'] <= 30
            and 0 <= row['development_cutoffs'] <= 30
            and 0 <= row['cutoffs'] <= 768,
            'Invalid evaluation',
        )
        total += row['development_seconds'] + row['probe_seconds']
        if name == 'start':
            continue
        t = row['training']
        require(
            fit['cache_bytes'] == 4 * 96 * 63 * 768 * 4
            and fit['peak_mib'] > 0
            and 0 < fit['build_seconds'] < fit['train_seconds']
            and t['tokens'] > t['targets'] >= 3072,
            'Invalid cache or training trace',
        )
        total += fit['train_seconds']
    require(total <= data['seconds'] + 0.002, 'Timing mismatch')
    scores = data['scores']
    check_scores(scores['start'], 192)
    require(set(scores) == {'start', *(k + i for k in KINDS for i in '12')}, 'Unexpected score inventory')
    pairs = data['paired']
    expect = set()
    gate = True
    for i in '12':
        for fold in 'ab':
            training = [metrics[f'{k}-{fold}{i}']['training'] for k in KINDS]
            require(all(t == training[0] for t in training), 'Exposure mismatch')
        for k in KINDS:
            row = scores[k + i]
            for side in ('taught', 'omitted'):
                check_scores(row[side], 192)
                require(
                    0 <= row['wrong_target'][side] <= 192 - row[side]['joint'], 'Invalid wrong-target count'
                )
            require(
                set(row['by_type']) == set(HALF)
                and sum(row['by_type'].values()) == row['taught']['joint']
                and all(0 <= row['by_type'][s] <= 2 * n for s, n in HALF.items()),
                'Type mismatch',
            )
            key = k + i + '_vs_omitted'
            check_pair(pairs[key], row['omitted']['joint'], row['taught']['joint'])
            expect.add(key)
        for before, after in [(0, 3), (1, 2), (0, 1), (3, 2)]:
            x, y = KINDS[before] + i, KINDS[after] + i
            key = y + '_vs_' + x
            check_pair(pairs[key], scores[x]['taught']['joint'], scores[y]['taught']['joint'])
            expect.add(key)
        a, b = [scores[k + i] for k in ('mixed', 'mixed-extra')]
        gate = (
            gate
            and b['taught']['joint'] >= a['taught']['joint'] + 5
            and b['wrong_target']['taught'] < a['wrong_target']['taught']
            and b['taught']['original'] >= a['taught']['original']
            and b['omitted']['joint'] >= a['omitted']['joint']
        )
    require(data['promising'] is gate and set(pairs) == expect, 'Decision or pairing drift')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=PLANS)
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    folder, run, _, _, _, digest = PLANS[args.study]
    raw = (ROOT / f'reports/{folder}-2026-12-31/aggregate.json').read_bytes()
    (check_capped if args.study == 'capped' else check_day)(json.loads(raw))
    print('Verified counts, comparisons, power, deadlines and decision')
    if args.replay:
        command = [
            sys.executable,
            '-m',
            'fastcycle.supervised',
            'audit',
            '--study',
            'study_' + args.study,
            '--run',
            str(ROOT / f'runs/{run}-2026-12-31'),
            '--plan-sha256',
            digest,
        ]
        require(subprocess.check_output(command, cwd=ROOT, timeout=420) == raw, 'Private replay mismatch')
        print('Reconstructed the aggregate from pinned artifacts and journals')


if __name__ == '__main__':
    main()
