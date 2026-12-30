"""Check the six-phase aggregate reports, optionally reconstructing them from local evidence."""

import argparse
import json
import re
import subprocess
import sys

from fastcycle.candidate_model import POLICIES
from fastcycle.gap import BASE, REPORTS, SEEDS
from fastcycle.gap_reference import BUDGETS
from fastcycle.study_candidates import winner
from fastcycle.study_depth import RECIPE, parameters
from fastcycle.study_gap import ARMS

from .overnight_evidence import ROOT, check_groups, check_pairs, require


def check_choices(data):
    metrics = data['metrics']
    control = metrics['base']
    coverage = data['coverage']
    n = coverage['training']
    require(
        n == coverage['groups'] == sum(coverage['counts'].values()) and coverage['development'] == 723,
        'Invalid exposure',
    )
    require(control == dict(correct=434, options=363), 'Changed development control')
    for policy in POLICIES:
        result = metrics[policy]
        check_pairs(result['paired'], 723, control['options'], result['options'])
        require(
            result['correct'] == result['options'] + 71 and len(result['seeds']) == 2, 'Wrong policy coverage'
        )
    require(data['selected'] == winner(metrics) == 'base', 'Wrong option policy')
    fits = data['training']['fits']
    require(set(fits) == {f'{k}-{s}' for k in POLICIES[:4] for s in SEEDS}, 'Missing head')
    for fit in fits.values():
        require(
            fit['unique'] == n
            and fit['draws'] == 4 * n
            and fit['steps'] == 4 * ((n + 63) // 64)
            and 0 <= fit['hard_draws'] <= fit['draws'],
            'Unpaired draws',
        )


def check_depth(data):
    check_groups(data['base'], 1021, ['by_family'])
    require(data['base']['correct'] == 434, 'Changed control')
    require(
        set(data['results']) == {f'{n}-{s}' for n in RECIPE['layers'] for s in SEEDS}, 'Missing size or seed'
    )
    for name, row in data['results'].items():
        layers, seed = name.split('-')
        coverage = data['coverage']['training'][seed]
        require(
            coverage['draws'] == coverage['unique_questions'] == sum(coverage['counts'].values()) == 1200,
            'Wrong training exposure',
        )
        require(
            row['parameters'] == parameters(int(layers)) and row['train_seconds'] > 0 and row['peak_mib'] > 0,
            'Changed model size or timing',
        )
        check_groups(row['score'], 1021, ['by_family'])
        check_pairs(row['paired'], 1021, 434, row['score']['correct'])
        for key in ('100', '200', '300'):
            require(
                row[key]['count'] == (1021 if key == '300' else 64) and 0 <= row['probe_correct'][key] <= 64,
                'Incomplete development check',
            )
        for k, r in row['by_group'].items():
            b = data['base_groups'][k]
            require(
                b['tasks'] == r['tasks'] and b['correct'] + r['wins'] - r['losses'] == r['correct'],
                'Incorrect route change',
            )


def check_diagnostic(diagnostic, depth):
    expected = set()
    for name, row in depth['results'].items():
        layers, seed = name.split('-')
        checks = diagnostic['checks'][name]
        require(
            0 <= checks['also_correct'] <= checks['equations_consistent'] == row['valid_traces'],
            'Invalid trace totals',
        )
        for other in ['base'] if layers == '12' else ['base', '12']:
            key = name + '_vs_' + other
            expected.add(key)
            earlier = depth['base'] if other == 'base' else depth['results']['12-' + seed]['score']
            check_pairs(diagnostic['paired'][key], 1021, earlier['correct'], row['score']['correct'])
    require(set(diagnostic['paired']) == expected, 'Invalid diagnostic contrasts')


def check_panel(data, choices):
    coverage = data['slm']['coverage']
    draw = coverage['draw']
    n = draw['items']
    require(
        n == sum(draw['by_source'].values()) == 216 and len(draw['by_source']) == draw['sources'] == 27,
        'Wrong panel coverage',
    )
    require(
        coverage['base'] == BASE
        and coverage['heads'] == [choices['training']['fits'][f'curriculum-{s}']['weights'] for s in SEEDS],
        'Model mismatch',
    )
    scores = data['metrics']
    require(
        set(scores) == set(ARMS) | set(BUDGETS) and set(data['references']) == set(BUDGETS), 'Missing arm'
    )
    for row in scores.values():
        check_groups(row, n, ['by_family', 'by_source', 'by_route'])
        require({k: v['tasks'] for k, v in row['by_source'].items()} == draw['by_source'], 'Source drift')
        for field in ('cutoffs', 'empty'):
            require(sum(v[field] for v in row['by_route'].values()) == row[field], 'Failure count drift')
    expected = {'primary_vs_base', 'gate_vs_primary', 'assisted_vs_primary'} | {
        f'{ref}_vs_{k}' for ref in BUDGETS for k in ARMS
    }
    require(set(data['paired']) == expected, 'Missing comparison')
    for name, pair in data['paired'].items():
        new, base = name.split('_vs_')
        a, b = scores[base]['correct'], scores[new]['correct']
        check_pairs(pair, n, a, b)
        require(
            pair['tasks'] == n
            and pair['baseline'] == a
            and pair['candidate'] == b
            and pair['delta_pp'] == round(100 * (b - a) / n, 3),
            'Wrong contrast',
        )


def replay(name, data):
    if name == 'diagnostic':
        return subprocess.check_output(
            [sys.executable, '-m', 'tools.depth_diagnostic'], cwd=ROOT, timeout=120
        )
    if name == 'panel':
        digest = data['lock']
        cmd = ['fastcycle.gap_report', '--digest', digest]
    else:
        digest = data['plan_sha256']
        cmd = [
            'fastcycle.supervised',
            'audit',
            '--study',
            'study_' + name,
            '--run',
            f'runs/{name}-gap-2026-12-30',
            '--plan-sha256',
            digest,
        ]
    require(re.fullmatch('[a-f0-9]{64}', digest), 'Invalid digest')
    return subprocess.check_output([sys.executable, '-m', *cmd], cwd=ROOT, timeout=420)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    raw = {
        name: (REPORTS / (name + '.json')).read_bytes()
        for name in ('candidates', 'depth', 'diagnostic', 'panel')
    }
    data = {name: json.loads(content) for name, content in raw.items()}
    check_choices(data['candidates'])
    check_depth(data['depth'])
    check_diagnostic(data['diagnostic'], data['depth'])
    check_panel(data['panel'], data['candidates'])
    print('All four aggregate reports are internally consistent', flush=True)
    if args.replay:
        for name, value in data.items():
            require(replay(name, value) == raw[name], 'Replay mismatch for ' + name)
            print(name + ' reproduced', flush=True)


if __name__ == '__main__':
    main()
