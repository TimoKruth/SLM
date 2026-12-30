"""Reject interventions that change training content in an order-only comparison."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

from fastcycle.learning_data import SEEDS, schedule
from screening.prepare import need

FIELDS = ('ids', 'labels', 'widths')


def fingerprint(records, index):
    digest = hashlib.sha256()
    for field in FIELDS:
        digest.update(records[field][index].tobytes())
    return digest.digest()


def verify(reference, candidate, tasks, window=400):
    """Match complete packed batches within windows. Keep every other slot fixed."""
    need(type(window) is int and window > 0 and len(tasks) > 0, 'Invalid order window')
    need(set(reference) == set(candidate) == set(FIELDS), 'Unexpected batch inventory')
    for key in FIELDS:
        a, b = reference[key], candidate[key]
        need(
            a.shape == b.shape and len(a) == len(tasks) and a.dtype == b.dtype and a.dtype.kind in 'iu',
            'Mismatched batch structure',
        )
    moved = 0
    for start in range(0, len(tasks), window):
        before, after = Counter(), Counter()
        for i in range(start, min(start + window, len(tasks))):
            a, b = fingerprint(reference, i), fingerprint(candidate, i)
            if tasks[i] != 'option':
                need(a == b, 'Modified non-choice batch')
                continue
            before[a] += 1
            after[b] += 1
            moved += int(a != b)
        need(before == after, 'Choice batch membership or multiplicity changed')
    return moved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True, choices=SEEDS)
    args = parser.parse_args()
    with np.load(args.reference, allow_pickle=False) as a, np.load(args.candidate, allow_pickle=False) as b:
        moved = verify(dict(a), dict(b), schedule(args.seed))
    print(f'Batch exposure matches. {moved} choice slots changed.')


if __name__ == '__main__':
    main()
