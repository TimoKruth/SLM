"""Read contiguous spans with a causal lower stack and optional bidirectional upper layers."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from screening.prepare import need
from slm.model import LanguageModel

from .span_data import MAX_LENGTH


def encoder_block(block, x, mask):
    b, t, d = x.shape
    attn = block.attn
    q, k, v = [
        z.reshape(b, t, attn.heads, attn.head_dim).transpose(0, 2, 1, 3)
        for z in mx.split(attn.qkv(block.norm1(x)), 3, axis=-1)
    ]
    value = mx.fast.scaled_dot_product_attention(
        attn.rope(q), attn.rope(k), v, scale=attn.head_dim**-0.5, mask=mask
    )
    x = x + attn.out(value.transpose(0, 2, 1, 3).reshape(b, t, d))
    h = block.norm2(x)
    return x + block.down(nn.silu(block.gate(h)) * block.up(h))


class Reader(nn.Module):
    def __init__(self, config, bidirectional):
        super().__init__()
        need(0 <= bidirectional <= config.layers, 'Invalid encoder depth')
        self.backbone = LanguageModel(config)
        self.causal = config.layers - bidirectional
        self.head = nn.Linear(config.dim, 2, bias=False)

    def __call__(self, ids, first):
        real = ids != 0
        mask = real[:, None, None, :]
        h = self.backbone.embedding(ids)
        for i, block in enumerate(self.backbone.blocks):
            h = block(h) if i < self.causal else encoder_block(block, h, mask)
        logits = self.head(self.backbone.norm(h))
        valid = real & (mx.arange(ids.shape[1])[None, :] >= first[:, None])
        return mx.where(valid[:, :, None], logits, -1e9).transpose(0, 2, 1)


def loss_fn(model, ids, labels):
    logits = model(ids, labels[:, 0])
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    spans = labels[:, 1:].reshape(ids.shape[0], -1, 2).transpose(0, 2, 1)
    selected = mx.take_along_axis(logp, mx.maximum(spans, 0), axis=-1)
    joint = mx.where(spans[:, 0, :] >= 0, mx.sum(selected, axis=1), -1e9)
    return -mx.mean(mx.logsumexp(joint, axis=1))


def best_span(item, logits):
    need(logits.shape == (2, len(item.ids)) and np.isfinite(logits).all(), 'Invalid reader scores')
    starts = np.arange(item.first, len(item.ids))[:, None]
    ends = starts + np.arange(MAX_LENGTH)[None, :]
    valid = ends < len(item.ids)
    scores = logits[0, starts] + logits[1, np.minimum(ends, len(item.ids) - 1)]
    scores[~valid] = -np.inf
    while np.isfinite(scores).any():
        i, j = np.unravel_index(scores.argmax(), scores.shape)
        start, end = int(starts[i, 0]), int(ends[i, j])
        if item.answer(start, end):
            return start, end
        scores[i, j] = -np.inf
    raise ValueError('No valid span')
