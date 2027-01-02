"""Reject impossible repeat quotas before building another private panel."""

import argparse
import json
from pathlib import Path

from tools.choice_capacity import bounds

PASSAGE = Path(__file__).resolve().parents[1] / 'reports/passage-2027-01-02/preparation.json'
PRECISION = PASSAGE.parents[1] / 'precision-2027-01-02/preparation.json'
RETENTION = PASSAGE.parents[1] / 'retention-2027-01-02/preparation.json'
LATEST = PASSAGE.parents[1] / 'conditional-2027-01-02/preparation.json'
INVENTORIES = (PASSAGE, PRECISION, RETENTION, LATEST)


def remaining(receipt):
    """Upper bounds within the last eligible frame, assuming one item per group."""
    coverage = receipt['coverage']
    table = coverage['capacity']
    used = coverage['choice_dev']
    if not table or set(used) - set(table):
        raise ValueError('Missing source accounting')
    bounds(table, max(row['upper'] for row in table.values()))
    if sum(used.values()) != coverage['items']:
        raise ValueError('Panel count mismatch')
    limits = {}
    for name, row in table.items():
        count = used.get(name, 0)
        if type(count) is not int or not 0 <= count <= row['upper']:
            raise ValueError('Invalid retired count')
        limits[name] = row['groups'] - count
    return limits


def combined(paths):
    limits = {}
    for path in paths:
        receipt = json.loads(path.read_bytes())
        for name, n in remaining(receipt).items():
            if name in limits and receipt['coverage']['capacity'][name]['groups'] > limits[name]:
                raise ValueError('Frame expanded or receipts out of order')
            limits[name] = n
    return limits


def deficits(limits, quotas):
    if not quotas or any(type(n) is not int or n < 1 for n in quotas.values()):
        raise ValueError('Expected positive source quotas')
    return {name: n - limits.get(name, 0) for name, n in quotas.items() if n > limits.get(name, 0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', type=Path, action='append')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--per-source', type=int)
    group.add_argument(
        '--quota', action='append', metavar='SOURCE=COUNT', help='Repeat for unequal source quotas'
    )
    args = parser.parse_args()
    limits = combined(args.receipt or INVENTORIES)
    print('Upper bounds within the prior eligible frame:', json.dumps(limits, sort_keys=True))
    print('Balanced maximum per source:', min(limits.values()))
    if args.per_source is not None or args.quota:
        quotas = dict.fromkeys(limits, args.per_source) if args.per_source is not None else {}
        for entry in args.quota or ():
            name, _, count = entry.partition('=')
            if not name or name in quotas or not count.isdecimal():
                parser.error('Expected unique SOURCE=COUNT entries')
            quotas[name] = int(count)
        try:
            short = deficits(limits, quotas)
        except ValueError as exc:
            parser.error(str(exc))
        if short:
            parser.error('Insufficient groups. Deficits ' + json.dumps(short, sort_keys=True))
    print('Recheck all exclusions, collisions and eligibility before drawing.')


if __name__ == '__main__':
    main()
