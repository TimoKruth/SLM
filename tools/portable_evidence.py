"""Cross-check prior public development and transfer scores using only the standard library."""

import json

from .learning_evidence import check_comparisons, check_development
from .overnight_evidence import ROOT, check_groups, check_pairs, require


def check(depth, ablation):
    old = depth['development']['metrics']
    new = ablation['metrics']
    check_development(old)
    check_development(new)
    require(set(old) == {'start', 'small1', 'small2', 'large1', 'large2'}, 'Missing depth endpoint')
    require(
        set(new) == {'start', 'margin1', 'margin2', 'ce1', 'ce2', 'frozen1', 'frozen2', 'slow1', 'slow2'},
        'Missing ablation endpoint',
    )
    for prev, name in [('start', 'start'), ('small1', 'margin1'), ('small2', 'margin2')]:
        require(
            all(old[prev][key] == new[name][key] for key in ('correct', 'tasks', 'by_route', 'by_family')),
            'Mismatched historical control',
        )
    check_comparisons(
        ablation, set(new) - {'start', 'margin1', 'margin2'}, {'ce': 'margin', 'slow': 'ce', 'frozen': 'ce'}
    )
    for section, n in [('development', 1021), ('external', 768)]:
        scores = depth[section]['metrics']
        require(set(scores) == set(old), 'Wrong depth inventory')
        if section == 'external':
            for row in scores.values():
                check_groups(row, n, ['by_subject'])
                require(
                    len(row['by_subject']) == 12
                    and all(v['tasks'] == 64 for v in row['by_subject'].values()),
                    'Unequal external quotas',
                )
        contrasts = depth[section]['paired']
        expected = {k + '_vs_start' for k in scores if k != 'start'} | {
            'large1_vs_small1',
            'large2_vs_small2',
        }
        require(set(contrasts) == expected, 'Wrong depth comparisons')
        for key, row in contrasts.items():
            name, base = key.split('_vs_')
            check_pairs(row, n, scores[base]['correct'], scores[name]['correct'])


def check_references(panel, replication, fallback):
    """Verify common artifacts across two distinct draws. Never pool their scores."""
    coverage = panel['slm']['coverage']
    require(
        coverage['base'] == replication['slm']['coverage']['weights']
        and coverage['short'] == fallback['training']['weights'],
        'Shared model or short-answer weights changed',
    )
    refs = panel['references']
    require(set(refs) == set(replication['references']) == {'qwen38', 'qwen4'}, 'Missing Qwen reference')
    for key, ref in refs.items():
        prev = replication['references'][key]
        require(ref['model'] == prev['model'], 'Different reference weights')
        require(ref['journal'] != prev['journal'] and ref['plan'] != prev['plan'], 'Reused panel evidence')
    counts = panel['slm']['methods']['primary']
    require(counts == {'option': 160, 'span': 16, 'causal': 40}, 'Unexpected route counts')
    scores = panel['metrics']
    for name in ('primary', *refs):
        score = scores[name]
        check_groups(score, 216, ('by_source', 'by_family', 'by_route'))
        require({k: r['tasks'] for k, r in score['by_route'].items()} == counts, 'Mismatched route coverage')
        for field in ('cutoffs', 'empty'):
            for group in ('by_route', 'by_source', 'by_family'):
                rows = score[group].values()
                require(
                    sum(r[field] for r in rows) == score[field]
                    and all(
                        type(r[field]) is int and 0 <= r[field] <= r['tasks'] - r['correct'] for r in rows
                    ),
                    'Inconsistent missed answers',
                )
    for key in refs:
        paired = panel['paired'][key + '_vs_primary']
        base, ref = scores['primary'], scores[key]
        check_pairs(paired, 216, base['correct'], ref['correct'])
        net = paired['candidate_only'] - paired['control_only']
        require(paired['delta_pp'] == round(net * 100 / 216, 3), 'Net comparison drift')
        options = ref['by_route']['option']['correct'] - base['by_route']['option']['correct']
        print(
            f'{key} vs primary on 216 groups: +{paired["candidate_only"]} -{paired["control_only"]}, net {net}, including {options} on choices'
        )


def main():
    def read(study, filename='aggregate.json'):
        return json.loads((ROOT / 'reports' / f'{study}-2026-12-30' / filename).read_bytes())

    check(read('long197'), read('ablation'))
    print('Historical depth results and paired ablation controls agree')
    check_references(
        read('gap', 'panel.json'), read('overnight', 'replication.json'), read('overnight', 'fallback.json')
    )


if __name__ == '__main__':
    main()
