"""Matched exposure and teacher-forced discrimination among same-type alternatives."""

import random
from collections import Counter, defaultdict

import numpy as np

from screening.prepare import need

from .acquisition_data import SIZE, STEPS, WIDTH
from .transfer_worker import targets

BATCH = 8
ROUND = SIZE // BATCH
MAX_BRANCHES = 24
FRAMES = 4


def training_frames(packed):
    """The unaugmented pack repeats its four headers. Reject any changed input or mask."""
    ids, masks = packed
    for array in (ids, masks):
        need(array.shape == (2 * FRAMES, SIZE, WIDTH) and array.dtype == np.int32, 'Wrong frame layout')
        need(np.array_equal(array[:FRAMES], array[FRAMES:]), 'Training frames differ')
    return ids[:FRAMES], masks[:FRAMES]


def schedule(rows, seed, grouped):
    need(len(rows) == SIZE, 'Invalid half')
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for i, row in enumerate(rows):
        buckets[row['kind'] if grouped else 'all'].append(i)
    for r in range(STEPS // ROUND):
        batches = []
        for key in sorted(buckets):
            group = buckets[key].copy()
            need(len(group) % BATCH == 0, 'Incomplete type batch')
            rng.shuffle(group)
            batches.extend(tuple(group[j : j + BATCH]) for j in range(0, len(group), BATCH))
        rng.shuffle(batches)
        for indices in batches:
            yield r % FRAMES, indices


def validate(rows, packed, mixed, grouped):
    """Check actual packed examples with multiplicity in every round."""
    need(len(mixed) == len(grouped) == STEPS, 'Incomplete schedule')
    ids, masks = packed
    for start in range(0, STEPS, ROUND):
        histograms = []
        for plan in (mixed, grouped):
            tally = Counter()
            for f, idx in plan[start : start + ROUND]:
                need(f == (start // ROUND) % FRAMES and len(idx) == BATCH, 'Changed frame or size')
                if plan is grouped:
                    need(len({rows[j]['kind'] for j in idx}) == 1, 'Mixed type batch')
                for j in idx:
                    tally[j, f, ids[f, j].tobytes(), masks[f, j].tobytes()] += 1
            need(
                sorted(k[0] for k in tally) == list(range(SIZE)) and sum(tally.values()) == SIZE,
                'Exposure drift',
            )
            histograms.append(tally)
        need(histograms[0] == histograms[1], 'Changed training tokens')


def branches(rows, packed):
    """One path per example. Including EOS lets a shorter answer compete with a longer one."""
    ids, masks = packed
    need(ids.shape == masks.shape and len(rows) == ids.shape[1], 'Wrong packing')
    sequences = []
    tree = defaultdict(set)
    for i, row in enumerate(rows):
        variants = {tuple(x[i, m[i] > 0].tolist()) for x, m in zip(ids, masks, strict=True)}
        need(len(variants) == 1, 'Targets changed across frames')
        sequence = variants.pop()
        sequences.append(sequence)
        for t, token in enumerate(sequence):
            tree[row['kind'], sequence[:t]].add(token)
    need(len(set(sequences)) == len(rows), 'Ambiguous tokenized targets')
    result = []
    for row, sequence in zip(rows, sequences, strict=True):
        alternatives = [sorted(tree[row['kind'], sequence[:t]]) for t in range(len(sequence))]
        count = sum(len(s) > 1 for s in alternatives)
        need(count and max(map(len, alternatives)) <= MAX_BRANCHES, 'Bad discriminator')
        result.append(
            [
                (s.index(y), s, 1 / count if len(s) > 1 else 0)
                for y, s in zip(sequence, alternatives, strict=True)
            ]
        )
    return result


def arguments(x, y, indices, table):
    positions, labels, weights = targets(x, y)
    candidates = np.zeros((len(labels), MAX_BRANCHES), dtype=np.int32)
    offsets = np.full(candidates.shape, -1e9, dtype=np.float32)
    offsets[:, 0] = 0
    gold = np.zeros(len(labels), dtype=np.int32)
    active = np.zeros(len(labels), dtype=np.float32)
    n = 0
    for index in indices:
        for correct, columns, weight in table[index]:
            need(columns[correct] == labels[n] and weights[n] > 0, 'Misaligned target')
            candidates[n, : len(columns)] = columns
            offsets[n, : len(columns)] = 0
            active[n] = weight
            gold[n] = correct
            n += 1
    need(n == np.count_nonzero(weights) and np.isclose(active.sum(), len(indices)), 'Wrong branch mass')
    return positions, labels, weights, candidates, offsets, gold, active


def objective(logits, labels, weights, candidates, offsets, gold, active):
    import mlx.core as mx
    import mlx.nn as nn

    standard = nn.losses.cross_entropy(logits, labels, reduction='none')
    subset = mx.take_along_axis(logits, candidates, axis=1) + offsets
    contrast = nn.losses.cross_entropy(subset, gold, reduction='none')
    return mx.sum(standard * weights) / mx.maximum(weights.sum(), 1) + 0.5 * mx.sum(
        contrast * active
    ) / mx.maximum(active.sum(), 1)


def discriminative_loss(net, h, positions, *labels):
    for layer in net.blocks[6:]:
        h = layer(h)
    h = h.reshape(-1, h.shape[-1])[positions]
    logits = net.embedding.as_linear(net.norm(h))
    return objective(logits, *labels)
