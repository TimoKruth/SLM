"""Portable validation of exposure, recall and carryover in factual adapter experiments."""

import argparse
import json
import subprocess
import sys
from datetime import datetime

from .overnight_evidence import ROOT, check_pairs, require

REPORTS = ROOT / 'reports/learning-2026-12-30'
RUN = ROOT / 'runs/recall-2026-12-30'
PLAN = '7ea810ae94ef80fdf045ab5d7ce6d7b24d90b9e09a1b828c6f473dee65f487cd'
KINDS = ['blocked', 'spaced', 'varied']
ARMS = {name + i for name in KINDS for i in ('1', '2')}


def check(data, learning):
    require(data['plan_sha256'] == PLAN, 'Unexpected recall plan')
    require(
        0 < data['phases']['recall'] <= data['seconds'] <= 1200
        and datetime.fromisoformat(data['finished']) <= datetime.fromisoformat('2026-12-30T21:00:00+01:00'),
        'Wrong deadline',
    )
    require(
        data['coverage'] == dict(training=240, omitted=96, recall=576, development=30, draws=7680),
        'Changed exposure',
    )
    results = data['metrics']
    require(set(results) == set(data['training']) == {'start', *ARMS}, 'Missing adapter')
    counts = {'original': 240, 'instruction': 240, 'omitted': 96}
    for name, row in results.items():
        require(
            all(type(row[k]) is int and 0 <= row[k] <= n for k, n in counts.items())
            and 0 <= row['dev_facts'] <= 30
            and row['development'] == 434 + row['dev_facts']
            and 0 <= row['cutoffs'] <= 576 - sum(row[k] for k in counts)
            and 0 <= row['first96'] <= min(row['original'], 96)
            and 0 <= row['instruction96'] <= min(row['instruction'], 96),
            'Invalid score',
        )
        fit = data['training'][name]
        require(fit['probe']['count'] == 576 and row['probe_seconds'] > 0, 'Missing recall journal')
        if name == 'start':
            prior = learning['recall']['start']
            require(
                row['first96'] == prior['exposed']
                and row['instruction96'] == prior['instruction']
                and row['omitted'] == prior['omitted']
                and row['dev_facts'] == 0,
                'Control disagreement',
            )
        else:
            require(
                fit['dev']['count'] == 30
                and 0 < fit['train_seconds'] < data['seconds']
                and fit['peak_mib'] > 0
                and row['development_seconds'] > 0
                and len(row['groups']) == 6
                and all(0 <= g <= 40 for g in row['groups'])
                and sum(row['groups']) == row['original'],
                'Training groups or timing drift',
            )
            tr = row['training']
            require(tr['tokens'] > tr['targets'] >= 7680 and len(tr['mean_loss']) == 6, 'Incomplete training')
    require(len({results[k]['training']['targets'] for k in ARMS}) == 1, 'Changed answer supervision')
    require(
        len({results[k]['training']['tokens'] for k in ARMS if not k.startswith('varied')}) == 1,
        'Unmatched fixed prompts',
    )
    pairs = data['paired']
    expected = set()
    for i in ('1', '2'):
        for new, base in [
            ('spaced', 'blocked'),
            ('varied', 'spaced'),
            ('spaced', 'start'),
            ('varied', 'start'),
        ]:
            a = 'start' if base == 'start' else base + i
            b = new + i
            key = b + '_vs_' + a
            expected.add(key)
            for k, n in counts.items():
                check_pairs(pairs[key][k], n, results[a][k], results[b][k])
    require(set(pairs) == expected, 'Wrong recall comparison')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    raw = (REPORTS / 'recall.json').read_bytes()
    data = json.loads(raw)
    check(data, json.loads((REPORTS / 'aggregate.json').read_bytes()))
    print('Adapter controls, recall groups and paired counts agree', flush=True)
    if args.replay:
        cmd = [
            sys.executable,
            '-m',
            'fastcycle.supervised',
            'audit',
            '--study',
            'study_recall',
            '--run',
            str(RUN),
            '--plan-sha256',
            data['plan_sha256'],
        ]
        require(subprocess.check_output(cmd, cwd=ROOT, timeout=420) == raw, 'Private audit mismatch')
        print('Reproduced adapter training traces and recall results')


if __name__ == '__main__':
    main()
