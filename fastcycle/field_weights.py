"""Half-specific question pooling. Count distinct training questions, never answer text."""

import numpy as np

from screening.prepare import need


def frequencies(tok, questions, vocab=16384):
    counts = np.zeros(vocab, dtype=np.int32)
    for question in questions:
        ids = tok.encode(question).ids
        need(ids and all(0 < i < vocab for i in ids), 'Invalid field token')
        counts[np.unique(ids)] += 1
    return counts


def idf(counts, n):
    need(
        n > 0 and counts.ndim == 1 and counts[0] == 0 and 0 <= counts.min() <= counts.max() <= n,
        'Bad frequencies',
    )
    return np.where(counts > 0, np.log((n + 1) / (1.0 + counts)), 0.0).astype(np.float32)


def encode(net, tok, requests, weights=None):
    import mlx.core as mx

    from .author_head import encode_fields
    from .joint_batch import pad
    from .prompt_readout import pooled

    if weights is None:
        return encode_fields(net, tok, requests)
    flat = [tok.encode(field).ids for req in requests for field in req]
    need(all(seq and 0 not in seq for seq in flat), 'Empty request field')
    ids = mx.array(pad(flat))
    embeddings = net.embedding(ids)
    ordinary = pooled(embeddings, ids != 0)
    w = weights[ids]
    total = mx.sum(w, axis=1, keepdims=True)
    mask = (mx.arange(len(flat))[:, None] % 3 != 0) & (total > 0)
    value = mx.sum(w[:, :, None] * embeddings, axis=1) / mx.maximum(total, 1e-8)
    return mx.where(mask, value, ordinary).reshape(len(requests), 3, -1)


def selector(double, dim=768, width=464):
    import mlx.core as mx
    import mlx.nn as nn

    from .prompt_readout import rms
    from .scale_head import ScaledSelector

    class Double(ScaledSelector):
        def __call__(self, z, fields):
            g = self.weights(fields[:, 0])
            q = mx.sum(g[:, :, None] * rms(fields[:, 1:]), axis=1)
            if z.ndim == 3:
                q = q[:, None, :]
            x = rms(rms(z) + 2 * rms(q))
            return z + nn.silu(x @ self.left) @ self.right

    return (Double if double else ScaledSelector)(True, dim, width)
