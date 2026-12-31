"""Compare the two training pools without reading predictions or generating answers."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from tools.overnight_evidence import require

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/lexical-2026-12-31/reservoir.json'


def fingerprints(stream):
    result = defaultdict(list)
    for src, p, a, g in stream:
        result[src].append(hashlib.sha256(json.dumps([p, a, g]).encode()).digest())
    return result


def compare():
    from fastcycle import bounded_pool as new
    from fastcycle import long_data as old

    source = {}
    corrected = fingerprints(new.reservoir(source))
    previous = fingerprints(old.reservoir())
    require(set(previous) == set(corrected) == set(source), 'Missing sources')
    for src, rows in source.items():
        a, b = previous[src], corrected[src]
        require(a[: len(b)] == b, 'Historical order or membership changed')
        rows.update(previous=len(a), extra=len(a) - len(b))
    return dict(
        cap=new.CAP,
        seed=new.SEED,
        source=source,
        code={
            p.stem: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(new.__file__), Path(old.__file__))
        },
    )


def check(data):
    require(
        data['cap'] == 3500
        and data['seed'] == 30124000
        and set(data['code']) == {'bounded_pool', 'long_data'},
        'Changed design',
    )
    for name, value in data['code'].items():
        require(
            hashlib.sha256((ROOT / 'fastcycle' / f'{name}.py').read_bytes()).hexdigest() == value,
            'Changed code',
        )
    total = 0
    for row in data['source'].values():
        require(
            all(type(v) is int and v >= 0 for v in row.values())
            and row['retained'] <= row['sampled'] == min(row['available'], data['cap'])
            and row['previous'] == row['retained'] + row['extra'] <= row['available'],
            'Invalid pool counts',
        )
        total += row['extra']
    require(total > 0, 'Missing historical discrepancy')
    print(
        f'{total} excess retained records in {sum(r["extra"] > 0 for r in data["source"].values())} sources'
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    saved = json.loads(OUT.read_bytes())
    check(saved)
    if args.replay:
        require(compare() == saved, 'Reservoir replay mismatch')


if __name__ == '__main__':
    main()
