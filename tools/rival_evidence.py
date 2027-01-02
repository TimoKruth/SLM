"""Public checks of cumulative counters, paired scores and the two eligibility rules."""

import json

from tools.experiment_log import require
from tools.tandem_evidence import ROOT as PRIOR
from tools.tandem_evidence import check_stage

ROOT = PRIOR.parent / 'rival-2027-01-02'


def check(receipt, result, prior):
    parent = prior['tracks']['351m']
    recipe = receipt['recipe']
    require(
        prior['plan_sha256'] == recipe['parent_plan']
        and prior['advance']['351m']
        and recipe['parent_step'] == parent['step'] == 2108
        and recipe['parent_tokens'] == parent['tokens'] == 3523049,
        'Invalid parent',
    )
    check_stage(
        receipt,
        result,
        window=4200,
        target=900,
        options={'4': 223, '5': 78, '8': 1},
        parents={'351m': parent},
    )
    losses = result['losses']
    for name, key in [('351m', '351m-end'), ('98m', '98m-start')]:
        require(abs(losses[name + '-start'] - prior['losses'][key]) <= 1e-5, 'Wrong starting loss')
        for s, d in prior['diagnostics'][key].items():
            require(
                result['diagnostics'][name + '-start'][s]['answer_tokens'] == d['answer_tokens'],
                'Wrong diagnostic cohort',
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
    print('Rival allocation, continuation, paired counts and decisions verified')
