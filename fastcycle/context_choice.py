"""Frozen contextual option features and a bounded residual choice head."""

import numpy as np

from screening.prepare import need

from .options import LIMIT

DIM = 768
WIDTH = 3 * DIM
HIDDEN = 64


def pool(h, encoded, ends):
    """Read each option in original coordinates, including when its position moved."""
    prefix = len(encoded.prefix)
    n = len(encoded.options)
    stem = h[:prefix].mean(axis=0)
    result = []
    for end, tokens in zip(ends[:n], encoded.options, strict=True):
        begin = end + 1 - len(tokens)
        need(prefix <= begin < end < len(encoded), 'Invalid option bounds')
        text = h[begin:end].mean(axis=0)
        result.append([h[end], text, text * stem])
    return np.array(result)


def normalize(views):
    need(views.ndim == 4 and views.shape[0] == 2 and views.shape[2] == 3, 'Expected paired features')
    z = views.mean(axis=0)
    z -= z.mean(axis=0, keepdims=True)
    return (z / np.sqrt((z * z).mean(axis=-1, keepdims=True) + 1e-6)).reshape(len(z), -1)


def groups(encoded):
    """Keep both orders together even at the 4,096-token padded limit."""
    batch = []
    for i in sorted(range(len(encoded)), key=lambda i: len(encoded[i])):
        if len(batch) == 8 or (len(batch) + 1) * 2 * len(encoded[i]) > 4096:
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


def extract(model, encoded, path, guard, notify):
    import mlx.core as mx

    from .joint_batch import pad

    matrix = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(len(encoded), LIMIT, WIDTH))
    logits = np.full((len(encoded), LIMIT), -np.inf, dtype=np.float32)
    count = 0
    padded = 0
    for indices in groups(encoded):
        guard()
        rows = []
        for i in indices:
            e = encoded[i]
            n = len(e.options)
            rows.extend(e.ordered(order) for order in (range(n), range(n - 1, -1, -1)))
        ids, ends = zip(*rows, strict=True)
        a = pad(ids)
        h = model.features(mx.array(a))
        selected = mx.take_along_axis(h, mx.maximum(mx.array(list(ends)), 0)[:, :, None], axis=1)
        scores = np.array(model.option(selected).squeeze(-1))
        hidden = np.array(h)
        padded += a.size
        for j, i in enumerate(indices):
            e = encoded[i]
            n = len(e.options)
            views = np.array([pool(hidden[k], e, ends[k]) for k in (2 * j, 2 * j + 1)])
            matrix[i, :n] = normalize(views)
            matrix[i, n:] = 0
            logits[i, :n] = scores[2 * j : 2 * j + 2, :n].mean(axis=0)
            need(np.isfinite(matrix[i]).all() and np.isfinite(logits[i, :n]).all(), 'Invalid features')
        count += len(indices)
        if count % 64 < len(indices) or count == len(encoded):
            notify(count, len(encoded))
    matrix.flush()
    return logits, padded


def initial(rng):
    left = rng.standard_normal((WIDTH, HIDDEN), dtype=np.float32) / np.float32(WIDTH**0.5)
    return [left, np.zeros((HIDDEN, 1), dtype=np.float32)]


def forward(x, params):
    left, right = params
    hidden = np.tanh(x.reshape(-1, x.shape[-1]) @ left)
    delta = np.tanh(hidden @ right).reshape(x.shape[:2])
    return hidden, delta


def gradient(x, base, targets, params):
    hidden, delta = forward(x, params)
    logits = base + delta
    shifted = logits - logits.max(axis=1, keepdims=True)
    prob = np.exp(shifted)
    denom = prob.sum(axis=1, keepdims=True)
    rows = np.arange(len(targets))
    loss = (np.log(denom[:, 0]) - shifted[rows, targets]).mean()
    prob /= denom
    prob[rows, targets] -= 1
    d = (prob * (1 - delta * delta) / len(targets)).reshape(-1, 1)
    g = (d @ params[1].T) * (1 - hidden * hidden)
    return float(loss), [x.reshape(-1, x.shape[-1]).T @ g, hidden.T @ d]


def adam(params, grads, moments, step):
    for w, g, (m, v) in zip(params, grads, moments, strict=True):
        m *= 0.9
        m += 0.1 * g
        v *= 0.999
        v += 0.001 * g * g
        change = (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
        w -= 0.001 * (change + 0.01 * w)


def decisions(logits, first, second):
    need(
        first.shape == second.shape == logits.shape
        and np.isfinite(logits).sum(axis=1).min() >= 2
        and all(np.all(np.abs(x) <= 1) for x in (first, second)),
        'Invalid corrections',
    )
    return {
        name: np.argmax(logits + d, axis=1).tolist()
        for name, d in (('control', 0), ('first', first), ('second', second), ('mean', (first + second) / 2))
    }
