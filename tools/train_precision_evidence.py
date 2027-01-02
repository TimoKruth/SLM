"""Public checks for the interleaved FP32 and BF16 comparison."""

import json
import math
import re
from datetime import datetime
from pathlib import Path

from tools.choice_capacity import preflight
from tools.experiment_log import require

ROOT = Path(__file__).resolve().parents[1] / 'reports/precision-2027-01-02'
PRIOR = ROOT.parent / 'passage-2027-01-02'


def check(receipt, result, prior):
    coverage = receipt['coverage']
    recipe = receipt['recipe']
    parent = prior['tracks']['351m']
    require(
        receipt['plan_sha256'] == result['plan_sha256']
        and recipe['parent_plan'] == prior['plan_sha256']
        and prior['advance']['351m']
        and recipe['parent_step'] == parent['cumulative_step'] == 6778
        and recipe['parent_tokens'] == parent['cumulative_tokens'] == 11284788,
        'Incorrect parent',
    )
    preflight(coverage['capacity'], quota=48, minimum=96, min_sources=2)
    require(coverage['choice_dev'] == dict(aqua_rat=48, race=48) and coverage['items'] == 96, 'Invalid panel')
    start, end, deadline = [datetime.fromisoformat(result[k]) for k in ('started', 'finished', 'deadline')]
    require(
        start < end <= deadline
        and (deadline - start).total_seconds() == recipe['seconds'] == 900
        and abs((end - start).total_seconds() - result['seconds']) <= 0.002,
        'Timing drift',
    )
    arms = result['arms']
    sizes = {'98m', '351m'}
    modes = ('fp32', 'bf16')
    require(
        set(arms) == {n + '-' + m for n in sizes for m in modes}
        and set(result['scores']) == set(result['speeds']) == sizes,
        'Missing arm',
    )
    require(
        sum(r['steps'] for r in arms.values()) == result['steps']
        and sum(r['tokens'] for r in arms.values()) == result['tokens']
        and sum(r['seconds'] for r in arms.values()) <= result['seconds']
        and math.isclose(result['wall_tokens_per_second'], result['tokens'] / result['seconds']),
        'Invalid exposure',
    )
    for row in arms.values():
        require(
            row['steps'] >= recipe['snapshot'] == 32
            and row['seconds'] >= recipe['active_seconds'] == 60
            and row['tokens'] > 0
            and re.fullmatch('[a-f0-9]{64}', row['journal']),
            'Invalid replica',
        )
    advance = True
    for name in sizes:
        s = result['speeds'][name]
        replicas = [arms[name + '-' + m] for m in modes]
        require(
            recipe['warmup'] == 8
            and s['steps'] == (min(r['steps'] for r in replicas) - 8) // 4 * 4
            and 0 < s['tokens'] <= min(r['tokens'] for r in replicas),
            'Unmatched prefix',
        )
        for r, seconds, rate in zip(replicas, s['seconds'], s['rates'], strict=True):
            require(0 < seconds < r['seconds'] and math.isclose(s['tokens'] / seconds, rate), 'Wrong speed')
        require(
            math.isclose(s['ratio'], s['rates'][1] / s['rates'][0])
            and 0 < s['interval'][0] <= s['interval'][1] < math.inf,
            'Wrong ratio',
        )
        score = result['scores'][name]
        pair = score['paired']
        fields = ['candidate_only', 'control_only', 'both_correct', 'both_missed']
        require(
            all(type(pair[k]) is int and pair[k] >= 0 for k in fields)
            and sum(pair[k] for k in fields) == pair['tasks'] == 96
            and pair['unscored'] == 0
            and pair['baseline'] == pair['both_correct'] + pair['control_only']
            and pair['candidate'] == pair['both_correct'] + pair['candidate_only']
            and pair['both_correct'] <= score['agreed'] <= pair['both_correct'] + pair['both_missed'],
            'Invalid pairs',
        )
        delta = 100 * (pair['candidate'] - pair['baseline']) / 96
        require(
            abs(pair['delta_pp'] - delta) < 0.00051
            and -100 <= pair['interval_pp'][0] <= pair['delta_pp'] <= pair['interval_pp'][1] <= 100,
            'Incorrect accuracy',
        )
        advance &= s['ratio'] >= 1.1 and pair['candidate'] >= pair['baseline'] - 2
    require(result['longer_trial'] is advance, 'Decision drift')


if __name__ == '__main__':
    check(
        json.loads((ROOT / 'preparation.json').read_bytes()),
        json.loads((ROOT / 'aggregate.json').read_bytes()),
        json.loads((PRIOR / 'aggregate.json').read_bytes()),
    )
    print('Training precision times, throughput, paired counts and recommendation verified')
