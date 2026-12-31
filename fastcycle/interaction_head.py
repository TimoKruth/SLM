"""Small position-free correction for a frozen question and option encoder."""

import numpy as np

from screening.prepare import need

from .options import LIMIT, parse_options

STEM, OPTION = 96, 24
WIDTH, DIM = 64, 32


def crop(ids, length):
    need(ids and 0 not in ids, 'Invalid token sequence')
    if len(ids) <= length:
        return ids
    half = length // 2
    return ids[:half] + ids[-half:]


def pack(tok, questions):
    stem = np.zeros((len(questions), STEM), dtype=np.int32)
    options = np.zeros((len(questions), LIMIT, OPTION), dtype=np.int32)
    clipped = dict(stems=0, options=0)
    for i, q in enumerate(questions):
        item = parse_options(q)
        need(item and 2 <= len(item.texts) <= LIMIT, 'Invalid options')
        ids = tok.encode(item.stem).ids
        clipped['stems'] += int(len(ids) > STEM)
        s = crop(ids, STEM)
        stem[i, : len(s)] = s
        for j, text in enumerate(item.texts):
            ids = tok.encode(text).ids
            clipped['options'] += int(len(ids) > OPTION)
            x = crop(ids, OPTION)
            options[i, j, : len(x)] = x
    return (
        stem,
        options,
        dict(
            clipped=clipped,
            rows=len(questions),
            tokens=int(np.count_nonzero(stem) + np.count_nonzero(options)),
            choices=int(np.count_nonzero(options[:, :, 0])),
        ),
    )


def tables(embedding):
    rng = np.random.default_rng(311240)
    w = rng.standard_normal((embedding.shape[1], WIDTH), dtype=np.float32) / np.float32(
        embedding.shape[1] ** 0.5
    )
    x = embedding @ w
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-8)


def create(attention):
    import mlx.core as mx
    import mlx.nn as nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.map = nn.Linear(WIDTH, DIM)
            self.compare = nn.Linear(4 * DIM, WIDTH)
            self.aggregate = nn.Linear(2 * WIDTH, DIM)
            self.output = mx.zeros((DIM, 1))

        def __call__(self, table, stem, options):
            batch, count, length = options.shape
            s = mx.tanh(self.map(table[stem]))
            o = mx.tanh(self.map(table[options]))
            valid = (stem != 0)[:, None, :]
            if attention:
                dots = (o.reshape(batch, -1, DIM) @ s.transpose(0, 2, 1)) * DIM**-0.5
                q = (mx.softmax(mx.where(valid, dots, -1e9), axis=-1) @ s).reshape(o.shape)
            else:
                q = (valid.astype(s.dtype) @ s) / mx.sum(valid, axis=-1, keepdims=True)
                q = mx.broadcast_to(q[:, None], o.shape)
            x = mx.tanh(self.compare(mx.concatenate([o, q, o * q, mx.abs(o - q)], axis=-1)))
            mask = (options != 0)[:, :, :, None]
            mean = mx.sum(mx.where(mask, x, 0), axis=2) / mx.maximum(1, mx.sum(mask, axis=2))
            best = mx.max(mx.where(mask, x, -2.0), axis=2)
            v = mx.tanh(self.aggregate(mx.concatenate([mean, best], axis=-1)))
            y = mx.tanh(v @ self.output).squeeze(-1)
            return mx.where(options[:, :, 0] != 0, y, 0.0)

    return Head()


def objective(model, table, s, o, logits, targets):
    import mlx.core as mx
    import mlx.nn as nn

    combined = mx.where(o[:, :, 0] != 0, logits + model(table, s, o), -1e9)
    return nn.losses.cross_entropy(combined, targets, reduction='mean')


def decisions(base, corrections):
    need(set(corrections) == {'uniform1', 'attention1', 'attention2', 'uniform2'}, 'Missing fits')
    need(
        base.ndim == 2
        and np.isfinite(base).sum(axis=1).min() >= 2
        and np.all(np.isfinite(base) | np.isneginf(base)),
        'Invalid base',
    )
    for scores in corrections.values():
        need(
            scores.shape == base.shape
            and np.all(np.abs(scores) <= 1)
            and np.all(scores[np.isneginf(base)] == 0),
            'Bad corrections',
        )
    scores = dict(control=base, **{k: base + v for k, v in corrections.items()})
    for k in ('uniform', 'attention'):
        scores[k] = base + (corrections[k + '1'] + corrections[k + '2']) / 2
    return {k: v.argmax(axis=1).tolist() for k, v in scores.items()}
