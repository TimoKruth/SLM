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


def main():
    def read(study):
        return json.loads((ROOT / 'reports' / f'{study}-2026-12-30' / 'aggregate.json').read_bytes())

    check(read('long197'), read('ablation'))
    print('Historical depth results and paired ablation controls agree')


if __name__ == '__main__':
    main()
