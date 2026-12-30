"""Measure label-order sensitivity without using source names or reference answers."""

from dataclasses import replace

import numpy as np

from screening.prepare import need

from .joint_batch import chunks, pad
from .options import LIMIT, encode_options, parse_options

POLICIES = ('dual', 'balanced', 'calibrated')
EXPLICIT = ('display', 'blank', 'inline')
MAX_ORDERS = 2 * LIMIT + 2


def permutations(n):
    need(2 <= n <= LIMIT, 'Option count out of range')
    forward = tuple(range(n))
    result = {}
    for i in range(n):
        order = forward[i:] + forward[:i]
        result[order] = None
        result[order[::-1]] = None
    return list(result)


def counts(parsed):
    if parsed.kind not in EXPLICIT:
        return dict.fromkeys(POLICIES, 2)
    n = len(permutations(len(parsed.texts)))
    return dict(dual=2, balanced=n, calibrated=n + 2)


def views(tok, p, mode):
    need(mode in POLICIES, 'Unknown choice policy')
    encoded = encode_options(tok, p)
    need(encoded is not None, 'Unsupported question')
    n = len(p.texts)
    orders = permutations(n)
    if mode == 'dual' or p.kind not in EXPLICIT:
        orders = orders[:2]
    items = [encoded.ordered(order) for order in orders]
    if mode == 'calibrated' and p.kind in EXPLICIT:
        blank = encode_options(tok, replace(p, stem=''))
        need(blank is not None, 'Invalid context-free input')
        items.extend(blank.ordered(order) for order in orders[:2])
    return items


def select(p, scores, mode):
    n = len(p.texts)
    count = counts(p)[mode]
    values = np.asarray(scores[:count, :n], dtype=np.float64)
    need(values.shape == (count, n) and np.isfinite(values).all(), 'Incomplete choice scores')
    if mode == 'calibrated' and p.kind in EXPLICIT:
        logits = values[:-2].mean(axis=0) - 0.5 * values[-2:].mean(axis=0)
    else:
        logits = values.mean(axis=0)
    return int(logits.argmax()), logits


def rank(model, tok, prompts, mode, guard, notify):
    import mlx.core as mx

    items = []
    for i, q in enumerate(prompts):
        for j, (seq, ends) in enumerate(views(tok, parse_options(q), mode)):
            items.append((i, seq, j, ends))
    scores = np.full((len(prompts), MAX_ORDERS, LIMIT), np.nan, dtype=np.float32)
    count = 0
    for group in chunks(items, 16, 4096):
        guard()
        logits = model.rank(mx.array(pad([g[1] for g in group])), mx.array([g[3] for g in group]))
        for (i, seq, j, ends), row in zip(group, logits.tolist(), strict=True):
            n = sum(e >= 0 for e in ends)
            scores[i, j, :n] = row[:n]
        count += len(group)
        if count % 128 < len(group) or count == len(items):
            notify(count, len(items))
    return scores


def analyze(prompts, scores, mode='calibrated'):
    need(scores.shape == (len(prompts), MAX_ORDERS, LIMIT) and scores.dtype == np.float32, 'Bad score shape')
    result = {}
    for policy in POLICIES[: POLICIES.index(mode) + 1]:
        answers = []
        evaluations = 0
        for p, row in zip(map(parse_options, prompts), scores, strict=True):
            n = len(p.texts)
            size = counts(p)
            need(np.isnan(row[size[mode] :]).all() and np.isnan(row[:, n:]).all(), 'Extra scores')
            j, _ = select(p, row, policy)
            evaluations += size[policy]
            answers.append(p.answers[j])
        result[policy] = (answers, evaluations)
    return result
