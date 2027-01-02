"""Check the math inventory, time split, controls and endpoint decisions."""

import json
from pathlib import Path

from tools.blank_evidence import check_controls
from tools.choice_capacity import preflight
from tools.experiment_log import require
from tools.tandem_evidence import check_stage

ROOT = Path(__file__).resolve().parents[1] / 'reports/conditional-2027-01-02'
PRIOR = ROOT.parent / 'passage-2027-01-02'


def check(receipt, result, prior):
    parent = prior['tracks']['351m']
    recipe = receipt['recipe']
    coverage = receipt['coverage']
    require(
        prior['plan_sha256'] == recipe['parent_plan']
        and prior['advance']['351m']
        and recipe['parent_step'] == parent['cumulative_step'] == 6778
        and recipe['parent_tokens'] == parent['cumulative_tokens'] == 11284788,
        'Invalid parent',
    )
    preflight(coverage['capacity'], quota=320, minimum=320, min_sources=1)
    require(
        coverage['choice_dev'] == recipe['quotas'] == {'aqua_rat': 320}
        and set(coverage['capacity']) == {'aqua_rat'}
        and coverage['choice_train']['aqua_rat'] == 6000
        and recipe['contrast_weight'] == 0.5
        and recipe['panel_seed'] == 27010331,
        'Invalid math design',
    )
    check_stage(receipt, result, window=2700, target=600, options={'5': 320}, parents={'351m': parent})
    check_controls(coverage, result, prior)
    t = result['tracks']['98m']
    require(t['source_tokens']['aqua_rat'] >= t['by_task']['choice'] > 0, 'Missing math exposure')
    losses = result['losses']
    small = result['scores']['98m']
    empty = small['empty']
    expected = {
        '98m': small['paired']['interval_pp'][0] > 0
        and empty['end']['full_minus_empty'] > empty['start']['full_minus_empty']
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
    print('Conditional math panel, time shares, controls and decisions verified')
