"""Cross-check public counts, paired changes and advancement gates without private data."""

import json
from datetime import datetime
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / 'reports/clues-2027-01-01'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check(receipt, report):
    coverage = receipt['coverage']
    require(
        receipt['plan_sha256'] == report['plan_sha256'] and coverage == report['coverage'], 'Receipt drift'
    )
    require(
        coverage['eligible'] + sum(coverage['removed'].values()) == coverage['candidates'], 'Filtering drift'
    )
    start, end, deadline = map(
        datetime.fromisoformat, [receipt['start'], report['finished'], receipt['deadline']]
    )
    require(
        report['started'] == receipt['start']
        and start < end <= deadline
        and (deadline - start).total_seconds() == 1800,
        'Wrong time window',
    )
    require(abs((end - start).total_seconds() - report['seconds']) <= 0.002, 'Elapsed time mismatch')
    scores = report['scores']
    costs = report['costs']
    kinds = ['repeat', 'vary', 'curate', 'balance']
    names = {f'{k}-{i}' for k in kinds for i in range(1, 4)}
    panels = coverage['counts']
    require(
        set(panels) == {'anchor', 'reserved', 'triviaqa', 'sciq'} and set(panels.values()) == {128},
        'Panel mismatch',
    )
    require(
        set(scores) == set(costs) == names | {'parent'} and report['responses'] == 13 * sum(panels.values()),
        'Missing endpoint',
    )
    require(report['updates'] == 6144 and {costs[n]['updates'] for n in names} == {512}, 'Wrong exposure')
    require(
        len({costs[n]['targets'] for n in names}) == 1
        and all(costs[n]['tokens'] >= costs[n]['targets'] >= 8192 for n in names),
        'Unmatched supervision',
    )
    for n, results in scores.items():
        require(set(results) == set(panels), 'Missing panel')
        for p, m in results.items():
            require(
                set(m) == {'correct', 'cutoffs', 'practiced'}
                and all(type(i) is int and 0 <= i <= panels[p] for i in m.values()),
                'Invalid count',
            )
            require(m['correct'] + m['cutoffs'] <= panels[p], 'Length stop scored correct')
            if p in ('sciq', 'triviaqa'):
                require(m['correct'] + m['practiced'] <= panels[p], 'Development answer overlap')

    def values(kind, p='reserved', field='correct'):
        return [scores[f'{kind}-{i}'][p][field] for i in range(1, 4)]

    for a, b in [('repeat', 'balance'), *zip(kinds, kinds[1:])]:
        row = report['contrasts'][b + '-' + a]
        net = [x - y for x, y in zip(values(b), values(a), strict=True)]
        require(row['questions'] == 128 and row['net_by_seed'] == net, 'Paired counts disagree')
        require(abs(row['delta_pp'] - 100 * sum(net) / 384) <= 0.00051, 'Wrong paired mean')
        lo, hi = row['interval_pp']
        require(-100 <= lo <= row['delta_pp'] <= hi <= 100, 'Invalid interval')
    primary = report['contrasts']['balance-repeat']

    def diff(panel, field):
        return sum(values('balance', panel, field)) - sum(values('repeat', panel, field))

    gates = dict(
        interval=primary['interval_pp'][0] > 0,
        consistent=min(primary['net_by_seed']) > 0,
        anchor=diff('anchor', 'correct') >= -6,
        stops=sum(diff(p, 'cutoffs') for p in panels) <= 6,
    )
    for p in ('triviaqa', 'sciq'):
        gates[p] = sum(values('balance', p)) >= 3 * (scores['parent'][p]['correct'] - 2)
    require(report['gates'] == gates and report['advance'] is all(gates.values()), 'Decision drift')


def main():
    check(*(json.loads((FOLDER / f'{name}.json').read_bytes()) for name in ('preparation', 'aggregate')))
    print('98M natural clues verified across 12 fits and 13 endpoints.')


if __name__ == '__main__':
    main()
