"""Reject impossible repeat quotas before building another private panel."""

import argparse
import json
from pathlib import Path

from tools.choice_capacity import bounds

LATEST = Path(__file__).resolve().parents[1] / 'reports/passage-2027-01-02/preparation.json'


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


def deficits(receipt, quotas):
    limits = remaining(receipt)
    if not quotas or any(type(n) is not int or n < 1 for n in quotas.values()):
        raise ValueError('Expected positive source quotas')
    return {name: n - limits.get(name, 0) for name, n in quotas.items() if n > limits.get(name, 0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', type=Path, default=LATEST)
    parser.add_argument('--per-source', type=int)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_bytes())
    limits = remaining(receipt)
    print('Upper bounds within the prior eligible frame:', json.dumps(limits, sort_keys=True))
    print('Balanced maximum per source:', min(limits.values()))
    if args.per_source is not None:
        short = deficits(receipt, dict.fromkeys(limits, args.per_source))
        if short:
            parser.error('Insufficient groups. Deficits ' + json.dumps(short, sort_keys=True))
    print('Recheck all exclusions, collisions and eligibility before drawing.')


if __name__ == '__main__':
    main()
