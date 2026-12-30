"""Pair a shuffled training view with its reverse and penalize order-dependent scores."""

import numpy as np

from screening.prepare import need

from .options import Encoded
from .span_data import POSITIONS
from .study_options import validate_batches


def reverse(ids, labels):
    """Use recorded end offsets to move complete option segments with their EOS."""
    ends = labels[1:]
    count = int((ends >= 0).sum())
    order = np.argsort(ends[:count]).tolist()
    markers = np.flatnonzero(ids == 4)
    need(len(markers) and count >= 2, 'Missing option boundaries')
    start = int(markers[-1]) + 2
    need(ids[start - 1] == 203, 'Expected answer delimiter')
    prefix = ids[:start].tolist()
    options = [None] * count
    for index in order:
        end = int(ends[index])
        need(start < end < len(ids) and ids[end] == 2, 'Bad option boundary')
        options[index] = ids[start : end + 1].tolist()
        start = end + 1
    seq, coords = Encoded(prefix, options).ordered(order[::-1])
    need(len(seq) == np.count_nonzero(ids), 'Lost option tokens')
    return seq, [int(labels[0]), *coords]


def batches(run):
    with np.load(run / 'batches.npz', allow_pickle=False) as data:
        ids, labels, widths = (data[key] for key in ('ids', 'labels', 'widths'))
    validate_batches(ids, labels, widths)
    for i, w in enumerate(widths):
        n = POSITIONS // int(w)
        x = ids[:, i].reshape(2, n, int(w))
        y = labels[:, i, :n]
        for j in range(n):
            seq, coords = reverse(x[1, j], y[1, j])
            x[0, j, : len(seq)] = seq
            y[0, j] = coords
        for start in [0, n // 2]:
            part = slice(start, start + n // 2)
            yield x[:, part].reshape(n, int(w)).astype(np.int32), y[:, part].reshape(n, -1)


def paired_loss(logits, targets):
    import mlx.core as mx
    import mlx.nn as nn

    ce = nn.losses.cross_entropy(logits, targets, reduction='mean')
    a, b = mx.split(logits, 2, axis=0)
    # The log-normalization constants cancel in KL(p||q) + KL(q||p).
    delta = mx.softmax(a, axis=-1) - mx.softmax(b, axis=-1)
    symmetric = 0.5 * mx.mean(mx.sum(delta * (a - b), axis=-1))
    return ce + 0.5 * symmetric


def objective(model, ids, labels):
    return paired_loss(model.rank(ids, labels[:, 1:]), labels[:, 0])
