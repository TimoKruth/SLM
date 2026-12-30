"""Concordance of correct vs incorrect choices from the same source and option count."""

import argparse
import hashlib
import json
from bisect import bisect_left, bisect_right
from collections import defaultdict

from . import choice_audit as audit
from .overnight_evidence import require

FILE = audit.OUT.with_name('pairs.json')


def concordance(rows, key):
    """Count ties explicitly. Do not treat repeated pairs as independent observations."""
    misses = sorted(r[key] for r in rows if not r['correct'])
    wins = ties = 0
    for row in rows:
        if row['correct']:
            i = bisect_left(misses, row[key])
            wins += i
            ties += bisect_right(misses, row[key]) - i
    return [wins, ties]


def cell(rows):
    return dict(
        n=len(rows),
        hits=sum(r['correct'] for r in rows),
        gap=concordance(rows, 'margin'),
        agreement=concordance(rows, 'agrees'),
    )


def compare(records):
    groups = defaultdict(list)
    for row in records:
        groups[row['source'], row['n']].append(dict(row, agrees=row['order'] == 'agree'))
    return dict(
        pooled=cell([r for group in groups.values() for r in group]),
        strata=[dict(source=s, choices=n, **cell(rows)) for (s, n), rows in sorted(groups.items())],
    )


def replay():
    previous = json.loads(audit.OUT.read_bytes())
    audit.check(previous)
    models = {}
    for name, records in audit.private_records():
        require(audit.summarize(records) == previous['models'][name], 'Previous choice audit changed')
        models[name] = compare(records)
    return dict(parent=hashlib.sha256(audit.OUT.read_bytes()).hexdigest(), models=models)


def count_pairs(row):
    return row['hits'] * (row['n'] - row['hits'])


def check(summary):
    raw = audit.OUT.read_bytes()
    parent = json.loads(raw)
    audit.check(parent)
    previous = json.loads(audit.PARENT.read_bytes())['metrics']
    require(summary['parent'] == hashlib.sha256(raw).hexdigest(), 'Parent changed')
    require(summary['models'].keys() == parent['models'].keys(), 'Missing model')
    inventory = None
    for name, model in summary['models'].items():
        cells = model['strata']
        groups = {(r['source'], r['choices']): r['n'] for r in cells}
        require(len(groups) == len(cells) and (inventory is None or inventory == groups), 'Group drift')
        inventory = groups
        by_source = previous[name + '-dual']['by_source']
        require(
            len({r['source'] for r in cells}) == len(cells)
            and all(by_source.get(r['source']) == dict(tasks=r['n'], correct=r['hits']) for r in cells),
            'Source totals disagree',
        )
        order = parent['models'][name]['order']
        yes, no = order['agree'], order['disagree']
        wins = yes['hits'] * (no['items'] - no['hits'])
        ties = sum(r['hits'] * (r['items'] - r['hits']) for r in (yes, no))
        require(model['pooled']['agreement'] == [wins, ties], 'Order pairs disagree')
        for row in [model['pooled'], *cells]:
            require(
                type(row['n']) is int
                and type(row['hits']) is int
                and 0 <= row['hits'] <= row['n']
                and row['n'] > 0,
                'Invalid totals',
            )
            for field in ('gap', 'agreement'):
                wins, ties = row[field]
                require(
                    all(type(v) is int and v >= 0 for v in (wins, ties)) and wins + ties <= count_pairs(row),
                    'Invalid pair counts',
                )
        sizes = parent['models'][name]['size']
        require({r['choices'] for r in cells} == set(map(int, sizes)), 'Unknown choice count')
        for size, expected in sizes.items():
            subset = [r for r in cells if r['choices'] == int(size)]
            require(
                sum(r['hits'] for r in subset) == expected['hits']
                and sum(r['n'] for r in subset) == expected['items'],
                'Size totals disagree',
            )
        for k in ('n', 'hits'):
            require(sum(r[k] for r in cells) == model['pooled'][k], 'Pooled totals disagree')


def report(rows):
    cells = [r for r in rows if count_pairs(r)]
    pairs = sum(map(count_pairs, cells))
    result = dict(questions=sum(r['n'] for r in cells), cells=len(cells), pairs=pairs)
    for key in ('gap', 'agreement'):
        twice = [2 * r[key][0] + r[key][1] for r in cells]
        rates = [w / (2 * count_pairs(r)) for w, r in zip(twice, cells, strict=True)]
        result[key] = dict(
            pooled=round(sum(twice) / (2 * pairs), 4) if pairs else None,
            macro=round(sum(rates) / len(cells), 4) if pairs else None,
            above_half=sum(r > 0.5 for r in rates),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    saved = json.loads(FILE.read_bytes())
    check(saved)
    if args.replay:
        require(saved == replay(), 'Private replay differs')
    for name, model in saved['models'].items():
        cells = model['strata']
        for description, rows in [
            ('pooled', [model['pooled']]),
            ('matched', cells),
            ('two or three', [r for r in cells if r['choices'] <= 3]),
            ('four or more', [r for r in cells if r['choices'] >= 4]),
        ]:
            print(name, description, report(rows))


if __name__ == '__main__':
    main()
