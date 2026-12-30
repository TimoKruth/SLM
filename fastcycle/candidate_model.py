"""Isolated choice features, competing candidates and confidence-gated verification."""

import numpy as np

from screening.prepare import need

from .joint_batch import chunks, pad
from .options import LIMIT, encode_options, parse_options

POLICIES = ['independent', 'comparator', 'verifier', 'curriculum', 'verifier_gate', 'curriculum_gate']


def features(model, tok, prompts, guard):
    import mlx.core as mx

    width = model.backbone.config.dim
    states = np.zeros((len(prompts), LIMIT, width), dtype=np.float32)
    dual = np.zeros((len(prompts), LIMIT, 2), dtype=np.float32)
    valid = np.zeros((len(prompts), LIMIT), dtype=bool)
    isolated, grouped = [], []
    for i, p in enumerate(prompts):
        ex = encode_options(tok, parse_options(p))
        need(ex is not None, 'Unsupported question')
        n = len(ex.options)
        valid[i, :n] = True
        isolated.extend((i, ex.prefix + o, j) for j, o in enumerate(ex.options))
        for k, order in enumerate((range(n), range(n - 1, -1, -1))):
            seq, ends = ex.ordered(order)
            grouped.append((i, seq, k, ends))
    for group in chunks(isolated, 16, 4096):
        guard()
        h = model.features(mx.array(pad([g[1] for g in group])))
        idx = mx.array([len(g[1]) - 1 for g in group])[:, None, None]
        hidden = np.asarray(mx.contiguous(mx.take_along_axis(h, idx, axis=1)))
        for (i, _, j), r in zip(group, hidden, strict=True):
            states[i, j] = r[0]
    for group in chunks(grouped, 16, 4096):
        guard()
        scores = model.rank(mx.array(pad([g[1] for g in group])), mx.array([g[3] for g in group]))
        for (i, _, k, _), r in zip(group, np.asarray(scores), strict=True):
            dual[i, :, k] = np.where(valid[i], r, 0)
    need(np.isfinite(states).all() and np.isfinite(dual).all(), 'Invalid cached features')
    return states, dual, valid


def base_scores(dual, valid):
    return np.where(valid, dual.mean(axis=-1), -1e9)


def decision(scores, base, gated):
    if not gated:
        return scores.argmax(axis=1)
    top = np.argsort(-base, axis=1, kind='stable')[:, :2]
    i = np.arange(len(base))
    first, second = top.T
    return np.where(
        (base[i, first] - base[i, second] < 0.8) & (scores[i, second] > scores[i, first]), second, first
    )


def epoch_order(difficulty, rng, epoch, curriculum):
    n = len(difficulty)
    if curriculum and epoch == 0:
        return np.argsort(difficulty, kind='stable')
    if curriculum and epoch == 3:
        hard = np.flatnonzero(difficulty >= -0.8)
        if len(hard):
            return rng.permutation(np.r_[rng.permutation(n)[: n // 2], rng.choice(hard, n - n // 2)])
    return rng.permutation(n)


def head(kind, width):
    import mlx.core as mx
    import mlx.nn as nn

    need(kind in POLICIES[:4], 'Unexpected scorer')
    verify = kind in ('verifier', 'curriculum')

    class Scorer(nn.Module):
        def __init__(self):
            super().__init__()
            dim = width if kind == 'independent' else 2 * width + 3 * int(verify)
            self.projection = nn.Linear(dim, 128)
            self.output = nn.Linear(128, 1, bias=False)
            if verify:
                self.output.weight = mx.zeros_like(self.output.weight)

        def __call__(self, h, dual, valid):
            x = h
            if kind != 'independent':
                center = (
                    mx.sum(h * valid[:, :, None], axis=1, keepdims=True)
                    / mx.sum(valid, axis=1)[:, None, None]
                )
                x = mx.concatenate([h, h - center], axis=-1)
            if verify:
                x = mx.concatenate([x, dual, mx.abs(dual[:, :, :1] - dual[:, :, 1:])], axis=-1)
            logits = self.output(nn.silu(self.projection(x))).squeeze(-1)
            if verify:
                logits = logits + mx.mean(dual, axis=-1)
            return mx.where(valid, logits, -1e9)

    return Scorer()


def objective(m, h, dual, valid, target, scale, margin):
    import mlx.core as mx
    import mlx.nn as nn

    logits = m(h, dual, valid)
    losses = nn.losses.cross_entropy(logits, target, reduction='none')
    winner = mx.take_along_axis(logits, target[:, None], axis=1).squeeze(1)
    rival = mx.max(mx.where(mx.arange(logits.shape[1])[None, :] == target[:, None], -1e9, logits), axis=1)
    return mx.sum((losses + margin * mx.maximum(0, 0.5 + rival - winner)) * scale) / mx.sum(scale)
