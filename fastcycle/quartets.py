"""Recombine only the correct options of four existing training questions."""

import random
from collections import Counter, defaultdict

import numpy as np

from benchmark_eval.tasks import normalized
from screening.prepare import need

from .options import Encoded, encode_options, parse_options
from .tandem_data import WIDTHS


def combine(rows):
    stems = {normalized(item.stem) for item, _, _ in rows}
    answers = [normalized(item.texts[y]) for item, _, y in rows]
    if len(rows) != 4 or len(stems) != 4 or len(set(answers)) != 4:
        return None
    if any(not a or any(a in stem for stem in stems) for a in answers):
        return None
    for i, (item, _, _) in enumerate(rows):
        if (set(answers) - {answers[i]}).intersection(map(normalized, item.texts)):
            return None
    options = [encoded.options[y] for _, encoded, y in rows]
    if len(set(map(tuple, options))) != 4:
        return None
    quartet = tuple(Encoded(encoded.prefix, options) for _, encoded, _ in rows)
    if max(map(len, quartet)) <= 512 and len({tuple(q.prefix) for q in quartet}) == 4:
        return quartet
    return None


def build(training, tok, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for source, prompt, y in training:
        item = parse_options(prompt)
        encoded = encode_options(tok, item)
        need(encoded and 0 <= y < len(encoded.options), 'Invalid training item')
        w = next(w for w in WIDTHS if len(encoded) <= w)
        groups[source, w].append((item, encoded, y))
    buckets = defaultdict(list)
    for (source, _), group in sorted(groups.items()):
        rng.shuffle(group)
        for i in range(0, len(group) - 3, 4):
            quartet = combine(group[i : i + 4])
            if quartet:
                width = next(w for w in WIDTHS if max(map(len, quartet)) <= w)
                buckets[source, width].append(quartet)
    return dict(buckets)


def inventory(buckets):
    counts = Counter()
    for (source, _), rows in buckets.items():
        counts[source] += len(rows)
    need(sum(counts.values()) >= 500 and len(counts) >= 4, 'Insufficient matching pool')
    return dict(counts)


def batch(buckets, rng):
    sources = sorted({s for s, _ in buckets})
    s = sources[int(rng.integers(len(sources)))]
    widths = [w for w in WIDTHS if (s, w) in buckets]
    sizes = np.array([len(buckets[s, w]) for w in widths])
    w = int(rng.choice(widths, p=sizes / sizes.sum()))
    rows = buckets[s, w]
    ids = np.zeros((2048 // w, w), dtype=np.int32)
    labels = []
    for i, index in enumerate(rng.integers(len(rows), size=len(ids) // 4)):
        order = rng.permutation(4).tolist()
        for j, view in enumerate(rows[index]):
            seq, ends = view.ordered(order)
            ids[4 * i + j, : len(seq)] = seq
            # Keep original coordinates across the shared permutation.
            labels.append([j, *ends[:4]])
    return s, ids, np.asarray(labels, dtype=np.int32)
