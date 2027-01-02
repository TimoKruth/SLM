"""Validate the public capacity ledger, decision rules and paired empty-stem controls."""

import json
from pathlib import Path

from tools.choice_capacity import preflight
from tools.experiment_log import require
from tools.tandem_evidence import check_stage

ROOT = Path(__file__).resolve().parents[1] / 'reports/switch-2027-01-02'
PRIOR = ROOT.parent / 'blank-2027-01-02'


def check(receipt, result, prior):
    parent = prior['tracks']['351m']
    recipe = receipt['recipe']
    coverage = receipt['coverage']
    require(
        prior['plan_sha256'] == recipe['parent_plan']
        and prior['advance']['351m']
        and recipe['parent_step'] == parent['cumulative_step'] == 3866
        and recipe['parent_tokens'] == parent['cumulative_tokens'] == 6431498,
        'Invalid prior endpoint',
    )
    preflight(coverage['capacity'], quota=64, minimum=256, min_sources=4)
    require(
        coverage['choice_dev'] == {s: 64 for s in ('aqua_rat', 'logiqa', 'medqa', 'race')}
        and all(coverage['capacity'][s]['upper'] >= n for s, n in coverage['choice_dev'].items()),
        'Impossible panel',
    )
    options = coverage['option_counts']
    require(options == {'4': 192, '5': 64}, 'Unexpected choice inventory')
    check_stage(receipt, result, window=3000, target=600, options=options, parents={'351m': parent})
    counts = coverage['quartets']
    require(
        len(counts) >= 4
        and sum(counts.values()) >= 500
        and all(
            type(n) is int and 0 < 4 * n <= coverage['choice_train'].get(s, 0) for s, n in counts.items()
        ),
        'Impossible quartet inventory',
    )
    small = result['tracks']['98m']
    updates = result['matching']['updates']
    questions = result['matching']['questions']
    natural = small['updates']['choice'] - updates
    require(
        type(updates) is int
        and updates == small['step'] // 4
        and type(questions) is int
        and questions % 4 == 0
        and 4 * updates <= questions <= 16 * updates
        and natural <= small['targets']['choice'] - questions <= 8 * natural,
        'Invalid matching exposure',
    )
    losses = result['losses']
    minimum = sum(n / int(k) for k, n in options.items()) / coverage['items']
    for name, key in [('351m', '351m-end'), ('98m', '98m-start')]:
        require(abs(losses[name + '-start'] - prior['losses'][key]) <= 1e-5, 'Wrong initial loss')
        for s, d in prior['diagnostics'][key].items():
            require(
                result['diagnostics'][name + '-start'][s]['answer_tokens'] == d['answer_tokens'],
                'Wrong diagnostic cohort',
            )
        scores = result['scores'][name]
        for when, col in [('start', 'baseline'), ('end', 'candidate')]:
            blank = scores['empty'][when]
            require(
                type(blank['correct']) is int
                and 0 <= blank['correct'] <= coverage['items']
                and blank['correct'] + blank['full_minus_empty'] == scores['paired'][col]
                and minimum - 1e-10 <= blank['confidence'] <= 1,
                'Invalid empty control',
            )
    expected = {
        '98m': result['scores']['98m']['paired']['interval_pp'][0] > 0
        and losses['98m-end'] <= 1.02 * losses['98m-start'],
        '351m': losses['351m-end'] <= 0.98 * losses['351m-start'],
    }
    require(result['advance'] == expected, 'Inconsistent decision')


if __name__ == '__main__':
    check(
        json.loads((ROOT / 'preparation.json').read_bytes()),
        json.loads((ROOT / 'aggregate.json').read_bytes()),
        json.loads((PRIOR / 'aggregate.json').read_bytes()),
    )
    print('Switch matching, controls, counts, time shares and decisions verified')
