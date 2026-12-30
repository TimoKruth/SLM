"""Portable checks of published schedules, paired scores and memorization diagnostics."""

import argparse
import json
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from .overnight_evidence import ROOT, check_groups, check_pairs, require

PLAN = 'ad9fb16a54f77402b2bf5b2ead1f6dff9c7be9b34dcf5872fbd6a3abf4c8f02b'
RUN = ROOT / 'runs/learning-2026-12-30'
REPORTS = ROOT / 'reports/learning-2026-12-30'
CONTROL = {'clean': 'raw', 'ordered': 'clean', 'repeat': 'clean'}
ARMS = {name + i for name in ('raw', *CONTROL) for i in ('1', '2')}
SEEDS = ['30125001', '30125002']
COUNTS = dict(option=1600, span=640, language=480, fact=480)


def check_comparisons(data, arms, control):
    metrics = data['metrics']
    pairs = data['paired']
    expected = set()
    for name in arms:
        base = control.get(name[:-1])
        for ref in ['start', base + name[-1]] if base else ['start']:
            key = name + '_vs_' + ref
            expected.add(key)
            row = pairs[key]
            a, b = metrics[ref], metrics[name]
            for field, n in (('overall', 1021), ('choices', 723)):
                before, after = (
                    (a, b) if field == 'overall' else (a['by_route']['option'], b['by_route']['option'])
                )
                x, y = before['correct'], after['correct']
                pair = row[field]
                check_pairs(pair, n, x, y)
                low, high = pair['interval_pp']
                require(
                    pair['tasks'] == n
                    and pair['baseline'] == x
                    and pair['candidate'] == y
                    and pair['delta_pp'] == round(100 * (y - x) / n, 3)
                    and -100 <= low <= high <= 100,
                    'Paired estimate drift',
                )
            retained = b['correct'] > a['correct'] and all(
                b['by_route'][t]['correct'] >= a['by_route'][t]['correct'] for t in ('option', 'span')
            )
            require(row['retained'] is retained, 'Decision drift')
    require(set(pairs) == expected, 'Unexpected comparison inventory')


def check_development(rows):
    for row in rows.values():
        check_groups(row, 1021, ['by_family', 'by_route'])
        require(
            {k: v['tasks'] for k, v in row['by_route'].items()} == dict(option=723, causal=157, span=141),
            'Route coverage drift',
        )
        require(
            all(
                0 <= v['limited'] <= v['tasks'] and 0 <= v['empty'] <= v['tasks']
                for v in row['by_route'].values()
            )
            and sum(v['cutoffs'] for v in row['by_family'].values())
            == sum(v['limited'] for v in row['by_route'].values()),
            'Stop counter drift',
        )


def check_fit(row, item, exposure):
    tr = row['training']
    counts = tr['counts']
    require({k: v['steps'] for k, v in counts.items()} == COUNTS, 'Update drift')
    for k, v in counts.items():
        require(
            0 <= v['clipped'] <= v['steps'] and v['examples'] == sum(exposure['draws'][k].values()),
            'Exposure drift',
        )
    for field in ('tokens', 'targets'):
        require(sum(t[field] for t in counts.values()) == tr[field] > 0, 'Position or target drift')
    require(
        item['trainable'] == 28320768
        and item['train_seconds'] > 0
        and item['peak_mib'] > 0
        and item['dev']['count'] == 1021
        and item['recall']['count'] == 288
        and row['inference_seconds'] > 0
        and tr['positions_per_second'] == round(tr['tokens'] / item['train_seconds'], 2),
        'Endpoint drift',
    )


def comparable_counts(row, select):
    return {
        k: {f: v[f] for f in ('steps', 'tokens', 'targets', 'examples')}
        for k, v in row['training']['counts'].items()
        if k in select
    }


def check(data):
    require(
        data['plan_sha256'] == PLAN
        and 0 < data['phases']['learning'] <= data['seconds'] <= 3000
        and datetime.fromisoformat(data['finished']) <= datetime.fromisoformat('2026-12-30T21:00:00+01:00'),
        'Wrong campaign or budget',
    )
    coverage = data['coverage']
    require(
        coverage['raw'] - coverage['clean']
        == sum(n for k, n in coverage['filters'].items() if k not in ('unusable_option', 'retired_overlap'))
        and coverage['development'] == 1021
        and coverage['recall'] == 288,
        'Filtering or evaluation count mismatch',
    )
    rows = data['metrics']
    require(
        set(data['recall']) == set(rows) == ARMS | {'start'} and set(data['training']) == ARMS, 'Missing fit'
    )
    prior = json.loads((ROOT / 'reports/ablation-2026-12-30/aggregate.json').read_bytes())['metrics']['start']
    require(rows['start'] == prior, 'Shared start drift')
    check_development(rows)
    check_comparisons(data, ARMS, CONTROL)
    for probe in data['recall'].values():
        require(
            all(type(probe[k]) is int and 0 <= probe[k] <= 96 for k in ('exposed', 'omitted', 'instruction'))
            and 0 <= probe['limited'] <= 288
            and probe['seconds'] > 0,
            'Invalid recall counts',
        )
    for i, seed in enumerate(SEEDS, 1):
        diff = data['difficulty'][seed]
        losses = diff['loss_by_quarter']
        require(
            0 <= diff['moved'] <= 1600 and sorted(losses) == losses and len(losses) == 4, 'Invalid curriculum'
        )
        exposure = coverage['seeds'][seed]
        for kind, count in [('raw', 1920), ('clean', 1920), ('repeat', 240)]:
            file = exposure['files'][kind]
            require(file['distinct']['fact'] == file['groups']['fact'] == count, 'Fact inventory drift')
        for kind in ('raw', *CONTROL):
            name = kind + str(i)
            check_fit(rows[name], data['training'][name], exposure)
            fields = {'raw': {'fact'}, 'repeat': set(COUNTS) - {'fact'}}.get(kind, set(COUNTS))
            require(
                comparable_counts(rows[name], fields) == comparable_counts(rows['clean' + str(i)], fields),
                'Matched batch totals differ',
            )
    elapsed = sum(v['train_seconds'] + rows[k]['inference_seconds'] for k, v in data['training'].items())
    require(
        elapsed + sum(v['seconds'] for v in data['recall'].values()) <= data['seconds'], 'Impossible timings'
    )


def replay(raw):
    from benchmark_eval.storage import sha
    from fastcycle import learning_data as source
    from fastcycle.study_learning import RECIPE

    with tempfile.TemporaryDirectory(dir=ROOT / 'runs') as tmp:
        folder = Path(tmp) / 'rebuilt'
        source.build(folder)
        require(
            sha(folder / 'manifest.json') == RECIPE['manifest'],
            'Could not reproduce training and recall inputs',
        )
    cmd = [
        sys.executable,
        '-m',
        'fastcycle.supervised',
        'audit',
        '--study',
        'study_learning',
        '--run',
        str(RUN),
        '--plan-sha256',
        PLAN,
    ]
    require(subprocess.check_output(cmd, cwd=ROOT, timeout=420) == raw, 'Private audit mismatch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    raw = (REPORTS / 'aggregate.json').read_bytes()
    check(json.loads(raw))
    print('Training exposure, development contrasts and recall totals are consistent', flush=True)
    if args.replay:
        replay(raw)
        print('Reproduced training inputs, tensor checks and all comparisons')


if __name__ == '__main__':
    main()
