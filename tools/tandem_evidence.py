"""Check the published timing, paired counts, loss and stage decisions without private files."""

import json
import math
import re
from datetime import datetime
from pathlib import Path

from tools.experiment_log import require

ROOT = Path(__file__).resolve().parents[1] / 'reports/tandem-2027-01-01'


def check_stage(receipt, result, *, window, target, options, parents):
    budget = receipt['recipe']
    coverage = receipt['coverage']
    tracks = result['tracks']
    names = {'98m', '351m'}
    require(receipt['plan_sha256'] == result['plan_sha256'], 'Wrong plan')
    require(set(tracks) == set(budget['tracks']) == set(result['scores']) == names, 'Missing track')
    start, end, deadline = [
        datetime.fromisoformat(result[key]) for key in ('started', 'finished', 'deadline')
    ]
    require(
        start < end <= deadline and (deadline - start).total_seconds() == budget['seconds'] == window,
        'Invalid window',
    )
    require(abs((end - start).total_seconds() - result['seconds']) <= 0.002, 'Invalid duration')
    active = sum(t['seconds'] for t in tracks.values())
    require(
        active <= result['seconds']
        and sum(t['step'] for t in tracks.values()) == result['steps']
        and sum(t['tokens'] for t in tracks.values()) == result['tokens'],
        'Wrong totals',
    )
    require(
        coverage['items'] == sum(coverage['choice_dev'].values()) == sum(options.values()), 'Changed panel'
    )
    for name, row in tracks.items():
        seconds = row['seconds']
        previous = parents.get(name, {})
        offset = previous.get('cumulative_step', previous.get('step', 0))
        total = offset + row['step']
        period = budget['tracks'][name]['period']
        if parents:
            base = previous.get('cumulative_tokens', previous.get('tokens', 0))
            require(
                row['cumulative_step'] == total and row['cumulative_tokens'] == base + row['tokens'],
                'Wrong cumulative exposure',
            )
        require(
            seconds >= budget['active_seconds'] == target
            and row['share_percent'] == round(100 * seconds / active, 4)
            and row['active_tokens_per_second'] == round(row['tokens'] / seconds, 2),
            'Wrong allocation',
        )
        require(
            row['checkpoint'] == f'checkpoint-{total:07d}'
            and set(row['hashes'])
            == {'model.safetensors', 'optimizer.npz', 'state.json', 'model_config.json'}
            and all(re.fullmatch('[a-f0-9]{64}', v) for v in row['hashes'].values()),
            'Incomplete endpoint',
        )
        require(
            sum(row['updates'].values()) == row['step']
            and row['updates']['choice'] == total // period - offset // period,
            'Invalid objective schedule',
        )
        require(
            sum(row['source_tokens'].values()) == row['tokens'] == sum(row['by_task'].values())
            and set(row['source_tokens']) <= set(coverage['train']['by_source']),
            'Wrong exposure',
        )
        scores = result['scores'][name]
        by_source = scores['by_source']
        require(
            {s: d['tasks'] for s, d in by_source.items()} == coverage['choice_dev']
            and all(0 <= d[k] <= d['tasks'] for d in by_source.values() for k in ('initial', 'final')),
            'Wrong source table',
        )
        pair = scores['paired']
        n = pair['tasks']
        require(
            pair['unscored'] == 0
            and n
            == coverage['items']
            == sum(pair[k] for k in ('both_correct', 'both_missed', 'candidate_only', 'control_only'))
            and all(
                type(pair[k]) is int and pair[k] >= 0
                for k in ('both_correct', 'both_missed', 'candidate_only', 'control_only')
            ),
            'Missing pairs',
        )
        for field, column, only in [
            ('baseline', 'initial', 'control_only'),
            ('candidate', 'final', 'candidate_only'),
        ]:
            require(
                pair[field]
                == pair['both_correct'] + pair[only]
                == sum(d[column] for d in by_source.values()),
                'Wrong hit count',
            )
        lo, hi = pair['interval_pp']
        require(
            -100 <= lo <= pair['delta_pp'] <= hi <= 100
            and abs(pair['delta_pp'] - 100 * (pair['candidate'] - pair['baseline']) / n) <= 0.00051,
            'Wrong paired delta',
        )
    losses = result['losses']
    require(
        set(losses) == {name + '-' + phase for name in names for phase in ('start', 'end')}
        and all(math.isfinite(v) and v > 0 for v in losses.values()),
        'Wrong losses',
    )
    require(result['option_counts'] == options, 'Choice count drift')
    counts = None
    for key, loss in losses.items():
        table = result['diagnostics'][key]
        current = {s: v['answer_tokens'] for s, v in table.items()}
        require(
            set(table) == {s for s, n in coverage['dev']['by_source'].items() if n}
            and min(current.values()) > 0
            and (counts is None or counts == current),
            'Mismatched loss cohorts',
        )
        counts = current
        require(
            math.isclose(
                loss, math.fsum(v['answer_loss'] for v in table.values()) / len(table), rel_tol=1e-12
            ),
            'Wrong macro loss',
        )


def check(receipt, result):
    check_stage(receipt, result, window=7200, target=1800, options={'4': 212, '5': 96, '8': 48}, parents={})
    losses = result['losses']
    advance = {
        '98m': result['scores']['98m']['paired']['interval_pp'][0] > 0
        and losses['98m-end'] <= 1.02 * losses['98m-start'],
        '351m': losses['351m-end'] < losses['351m-start'],
    }
    require(advance == result['advance'], 'Decision drift')


if __name__ == '__main__':
    check(
        json.loads((ROOT / 'preparation.json').read_bytes()),
        json.loads((ROOT / 'aggregate.json').read_bytes()),
    )
    print('Tandem exposure, time shares, paired counts and decisions verified')
