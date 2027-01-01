"""Verify the interleaving counts and retention decision with the public evidence alone."""

import json
from datetime import datetime
from pathlib import Path

from tools.clues_evidence import require

FOLDER = Path(__file__).resolve().parents[1] / 'reports/interleave-2027-01-01'


def check(receipt, result):
    coverage = receipt['coverage']
    require(
        receipt['plan_sha256'] == result['plan_sha256'] and coverage == result['coverage'], 'Receipt mismatch'
    )
    require(
        coverage['eligible'] + sum(coverage['removed'].values()) == coverage['candidates'], 'Filtering drift'
    )
    start, end, deadline = map(
        datetime.fromisoformat, [receipt['start'], result['finished'], receipt['deadline']]
    )
    require(
        result['started'] == receipt['start']
        and start < end <= deadline
        and (deadline - start).total_seconds() == 1800,
        'Wrong time window',
    )
    require(abs((end - start).total_seconds() - result['seconds']) <= 0.002, 'Elapsed time mismatch')
    scores = result['scores']
    costs = result['costs']
    names = {f'{k}-{i}' for k in ('control', 'mixed') for i in range(1, 4)}
    panels = dict(first=96, second=96, reserved=96, development=256)
    require(
        set(scores) == set(costs) == names | {'parent'} and result['responses'] == 7 * sum(panels.values()),
        'Missing endpoint',
    )
    require(result['updates'] == 4608 and {costs[n]['updates'] for n in names} == {768}, 'Wrong updates')
    require(len({costs[n]['tokens'] for n in names}) == 1, 'Mismatched inputs')
    for kind in ('control', 'mixed'):
        require(len({costs[n]['targets'] for n in names if n.startswith(kind)}) == 1, 'Uneven targets')
    require(
        costs['mixed-1']['targets'] - costs['control-1']['targets'] >= 6144, 'Missing background supervision'
    )
    for results in scores.values():
        require(set(results) == set(panels), 'Missing panel')
        for p, m in results.items():
            require(
                set(m) == {'correct', 'cutoffs', 'practiced', 'background'}
                and all(type(i) is int and 0 <= i <= panels[p] for i in m.values()),
                'Invalid count',
            )
            require(m['correct'] + m['cutoffs'] <= panels[p], 'Length stop scored correct')
            require(m['practiced'] + m['background'] <= panels[p], 'Overlapping answers')
            if p == 'development':
                require(
                    m['correct'] + m['practiced'] + m['background'] <= panels[p], 'Development answer overlap'
                )

    def diff(panel, field):
        return [
            scores[f'mixed-{i}'][panel][field] - scores[f'control-{i}'][panel][field] for i in range(1, 4)
        ]

    net = [
        x + y
        for x, y in zip(diff('development', 'practiced'), diff('development', 'background'), strict=True)
    ]
    row = result['collisions']
    require(row['questions'] == 256 and row['net_by_seed'] == net, 'Paired counts disagree')
    require(abs(row['delta_pp'] - 100 * sum(net) / 768) <= 0.00051, 'Wrong paired mean')
    lo, hi = row['interval_pp']
    require(-100 <= lo <= row['delta_pp'] <= hi <= 100, 'Invalid interval')
    gates = dict(
        interval=hi < 0,
        consistent=max(net) < 0,
        development=sum(scores[f'mixed-{i}']['development']['correct'] for i in range(1, 4))
        >= 3 * scores['parent']['development']['correct'],
        stops=sum(sum(diff(p, 'cutoffs')) for p in panels) <= 6,
    )
    for p in ('first', 'second', 'reserved'):
        gates[p] = sum(diff(p, 'correct')) >= -6
    require(result['gates'] == gates and result['advance'] is all(gates.values()), 'Decision drift')


if __name__ == '__main__':
    check(*(json.loads((FOLDER / f'{name}.json').read_bytes()) for name in ('preparation', 'aggregate')))
    print('98M mixed supervision verified across six fits and seven endpoints.')
