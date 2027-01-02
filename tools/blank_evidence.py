"""Validate the public capacity ledger, decision rules and paired empty-stem controls."""

import json
from pathlib import Path

from tools.choice_capacity import preflight
from tools.experiment_log import require
from tools.tandem_evidence import check_stage

ROOT = Path(__file__).resolve().parents[1] / 'reports/blank-2027-01-02'
PRIOR = ROOT.parent / 'rival-2027-01-02'


def check(receipt, result, prior):
    parent = prior['tracks']['351m']
    recipe = receipt['recipe']
    coverage = receipt['coverage']
    require(
        prior['plan_sha256'] == recipe['parent_plan']
        and prior['advance']['351m']
        and recipe['parent_step'] == parent['cumulative_step'] == 3162
        and recipe['parent_tokens'] == parent['cumulative_tokens'] == 5265894,
        'Invalid prior endpoint',
    )
    preflight(coverage['capacity'], quota=96, minimum=240, min_sources=3)
    require(
        coverage['choice_dev'] == {s: 96 for s in ('aqua_rat', 'logiqa', 'medqa', 'race')}
        and all(coverage['capacity'][s]['upper'] >= n for s, n in coverage['choice_dev'].items()),
        'Impossible panel',
    )
    options = coverage['option_counts']
    require(options == {'4': 288, '5': 96}, 'Unexpected choice inventory')
    check_stage(receipt, result, window=3000, target=600, options=options, parents={'351m': parent})
    check_controls(coverage, result, prior)
    losses = result['losses']
    expected = {
        '98m': result['scores']['98m']['paired']['interval_pp'][0] > 0
        and losses['98m-end'] <= 1.02 * losses['98m-start'],
        '351m': losses['351m-end'] <= 0.98 * losses['351m-start'],
    }
    require(result['advance'] == expected, 'Inconsistent decision')


def check_controls(coverage, result, prior):
    options = coverage['option_counts']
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


if __name__ == '__main__':
    check(
        json.loads((ROOT / 'preparation.json').read_bytes()),
        json.loads((ROOT / 'aggregate.json').read_bytes()),
        json.loads((PRIOR / 'aggregate.json').read_bytes()),
    )
    print('Blank controls, counts, time shares and decisions verified')
