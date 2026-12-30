"""Cross-check published counts or reproduce the overnight audits without model inference."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'reports/overnight-2026-12-30'
STUDIES = {
    'options': ('options_eval', 'options-eval'),
    'joint': ('joint_eval', 'joint-eval'),
    'speed': ('joint_speed', 'joint-speed'),
    'packed': ('packed', 'packed'),
    'compact': ('compact', 'compact'),
    'fallback': ('fallback', 'fallback'),
    'consistency': ('consistency', 'consistency'),
    'composition': ('composition', 'composition'),
    'blind': ('blind', 'blind'),
}
FILES = (*STUDIES, 'replication', 'answer-alignment')


def require(ok, what):
    if not ok:
        raise ValueError(what)


def check_pairs(counts, n, control, candidate):
    keys = ('both_correct', 'both_missed', 'candidate_only', 'control_only')
    require(all(type(counts[k]) is int and counts[k] >= 0 for k in keys), 'Invalid paired counts')
    require(sum(counts[k] for k in keys) == n and counts['unscored'] == 0, 'Incomplete pairs')
    require(
        counts['both_correct'] + counts['control_only'] == control
        and counts['both_correct'] + counts['candidate_only'] == candidate,
        'Inconsistent paired gains or losses',
    )


def check_groups(metric, total, groups):
    require(metric['tasks'] == total and 0 <= metric['correct'] <= total, 'Incorrect denominator')
    for key in groups:
        rows = metric[key].values()
        require(
            all(0 <= r['correct'] <= r['tasks'] for r in rows)
            and sum(r['correct'] for r in rows) == metric['correct']
            and sum(r['tasks'] for r in rows) == total,
            'Inconsistent breakdown ' + key,
        )


def check(e):
    comparison = e['replication']
    require(
        comparison['coverage']['items'] == sum(comparison['coverage']['by_source'].values()) == 464,
        'Invalid internal comparison',
    )
    scores = comparison['metrics']
    required = {'original', 'direct', 'likelihood', 'routed', 'qwen38', 'qwen4'}
    require(set(scores) == required, 'Missing comparison arm')
    for row in scores.values():
        check_groups(row, 464, ('by_family', 'by_source', 'by_route'))
    for name, pair in comparison['paired'].items():
        candidate, control = name.split('_vs_')
        check_pairs(pair, 464, scores[control]['correct'], scores[candidate]['correct'])
    require(
        {'routed_vs_likelihood', 'direct_vs_original'} <= comparison['paired'].keys(),
        'Missing primary contrasts',
    )
    joint = e['joint']
    base = joint['metrics']['routed']
    check_groups(base['breadth'], 1021, ('by_route', 'by_family'))
    original = e['options']['metrics']['original']['correct']
    require(original == joint['metrics']['original']['breadth']['correct'], 'Different September controls')
    weights = joint['training']['training']['weights']
    require(
        weights == comparison['slm']['coverage']['weights'] == e['compact']['journals']['fp32']['weights'],
        'Backbone mismatch',
    )
    for section, n in [('breadth', 1021), ('free', 448)]:
        row = e['speed']['sections'][section]
        require(row['matches'] == row['items'] == n, 'Serial comparison mismatch')
        variants = e['packed']['sections'][section]
        require(set(variants) == {'arrival', 'grouped', 'release'}, 'Missing schedule')
        for r in variants.values():
            require(
                r['matches'] == r['checked'] == 2 * n
                and len(r['seconds']) == 2
                and all(t > 0 for t in r['seconds']),
                'Queue comparison mismatch',
            )
    composition = e['composition']
    adapters = composition['coverage']['adapters']
    require(
        adapters
        == {'short': e['fallback']['training']['weights'], 'choice': e['consistency']['training']['weights']},
        'Wrong adapters',
    )
    require(
        e['answer-alignment']['plan_sha256'] == e['fallback']['plan_sha256'], 'Reassignment source mismatch'
    )
    require(
        set(composition['metrics']) == {'fp32-short', 'fp32-both', 'int8-short', 'int8-both'},
        'Incomplete composition',
    )
    for name, row in composition['metrics'].items():
        mode, configuration = name.split('-')
        control = e['compact']['metrics'][mode]
        require(
            composition['coverage']['modes'][mode] == e['compact']['journals'][mode]['weights'],
            'Wrong precision',
        )
        check_groups(row['breadth'], 1021, ('by_family',))
        check_pairs(row['paired_vs_base'], 1021, control['breadth']['correct'], row['breadth']['correct'])
        require(
            row['reading'] == control['reading'] and row['reading']['tasks'] == 448, 'Passage scores changed'
        )
        if mode == 'fp32':
            require(not row['changed_vs_serial_fp32'], 'FP32 composition changed')
            if configuration == 'short':
                require(
                    row['breadth']['correct'] == e['fallback']['metrics']['adapter']['correct'],
                    'Short-answer result mismatch',
                )
    blind = e['blind']
    require(
        blind['coverage']['adapters'] == adapters
        and blind['coverage']['modes'] == composition['coverage']['modes'],
        'Frozen endpoints changed',
    )
    totals = blind['coverage']['draw']
    require(
        totals['items'] == sum(sum(v.values()) for v in totals['counts'].values()) == 816, 'Wrong panel size'
    )
    require(set(blind['metrics']) == set(composition['metrics']) | {'fp32-base'}, 'Missing sealed arm')
    for row in blind['metrics'].values():
        check_groups(row, 816, ('by_source', 'by_method', 'by_family'))
        for method, counts in totals['counts'].items():
            require(row['by_method'][method]['tasks'] == sum(counts.values()), 'Route coverage drift')
    for name, a, b, method in [
        ('primary_short', 'fp32-base', 'fp32-short', 'causal'),
        ('choice', 'fp32-short', 'fp32-both', 'option'),
        ('int8_short', 'fp32-short', 'int8-short', None),
        ('int8_both', 'fp32-both', 'int8-both', None),
    ]:
        earlier, later = blind['metrics'][a], blind['metrics'][b]
        if method:
            earlier, later = earlier['by_method'][method], later['by_method'][method]
        pair = blind['paired'][name]
        require(
            pair['baseline'] == earlier['correct']
            and pair['candidate'] == later['correct']
            and pair['tasks'] == earlier['tasks'],
            'Wrong contrast',
        )
        check_pairs(pair, earlier['tasks'], earlier['correct'], later['correct'])


def command(name, row):
    prefix = [sys.executable, '-m']
    if name == 'answer-alignment':
        return prefix + ['fastcycle.answer_alignment']
    if name == 'replication':
        digest = row['participants']
        require(re.fullmatch('[a-f0-9]{64}', digest), 'Invalid participant digest')
        return prefix + ['fastcycle.replication_report', '--digest', digest]
    study, run = STUDIES[name]
    digest = row['plan_sha256']
    require(re.fullmatch('[a-f0-9]{64}', digest), 'Invalid plan digest')
    return prefix + [
        'fastcycle.supervised',
        'audit',
        '--study',
        'study_' + study,
        '--run',
        'runs/' + run + '-2026-12-30',
        '--plan-sha256',
        digest,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--replay', action='store_true', help='Use private local journals for byte-for-byte replay'
    )
    args = parser.parse_args()
    raw = {name: (FOLDER / (name + '.json')).read_bytes() for name in FILES}
    data = {name: json.loads(content) for name, content in raw.items()}
    check(data)
    print(f'{len(raw)} aggregate files internally consistent', flush=True)
    if args.replay:
        for name, row in data.items():
            output = subprocess.check_output(command(name, row), cwd=ROOT, timeout=300)
            require(output == raw[name], name + ' differs from the private replay')
            print(name + ' reproduced', flush=True)


if __name__ == '__main__':
    main()
