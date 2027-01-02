"""Check the math inventory, time split, controls and endpoint decisions."""

import json
from datetime import datetime
from pathlib import Path

from tools.choice_capacity import preflight
from tools.experiment_log import require
from tools.retention_evidence import check_progress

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
    start, end, deadline = [datetime.fromisoformat(result[k]) for k in ('started', 'finished', 'deadline')]
    require(
        result['status'] == 'interrupted'
        and result['reason'] == 'Mains required'
        and start < end < deadline
        and (deadline - start).total_seconds() == recipe['seconds'] == 2700
        and abs((end - start).total_seconds() - result['seconds']) <= 0.002
        and result['plan_sha256'] == receipt['plan_sha256']
        and recipe['active_seconds'] == 600,
        'Invalid stop',
    )
    require(
        result['graded'] == 0
        and result['retired'] == coverage['items'] == 320
        and coverage['option_counts'] == {'5': 320}
        and not {'advance', 'teacher', 'scores', 'losses', 'locked'}.intersection(result),
        'Partial decision',
    )
    check_progress(recipe, result, parent, tolerance=0.2)
    for name, t in result['tracks'].items():
        offset = parent['cumulative_step'] if name == '351m' else 0
        base = parent['cumulative_tokens'] if name == '351m' else 0
        require('blind' not in t and len(t['saved']) == 1, 'Unexpected endpoint')
        save = t['saved'][0]
        require(
            save['step'] == offset + 10 < t['cumulative_step']
            and base < save['tokens'] < t['cumulative_tokens']
            and 0 < save['seconds'] < t['seconds'] < recipe['save_seconds'] == 300,
            'Invalid interrupted save',
        )
    small = result['tracks']['98m']
    require(small['source_tokens']['aqua_rat'] >= small['by_task']['choice'] > 0, 'Missing math exposure')


if __name__ == '__main__':
    check(
        json.loads((ROOT / 'preparation.json').read_bytes()),
        json.loads((ROOT / 'aggregate.json').read_bytes()),
        json.loads((PRIOR / 'aggregate.json').read_bytes()),
    )
    print('Conditional math interruption, exposure and early saves verified')
