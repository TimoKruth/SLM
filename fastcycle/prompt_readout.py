"""Neural answer generation from frozen causal states with an optional prompt path."""

import math
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn

from screening.prepare import need

from .decoding import decode


def rms(x):
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)


class Readout(nn.Module):
    def __init__(self, persistent, dim=768, width=464):
        super().__init__()
        self.left = mx.random.normal((dim, width)) / math.sqrt(dim)
        self.right = mx.zeros((width, dim))
        self.persistent = persistent

    def __call__(self, z, q):
        x = rms(z)
        if self.persistent:
            x = rms(x + rms(q))
        return z + nn.silu(x @ self.left) @ self.right


def pooled(embeddings, mask):
    return mx.sum(mx.where(mask[:, :, None], embeddings, 0), axis=1) / mx.sum(mask, axis=1, keepdims=True)


def features(net, ids, prompt_mask, positions):
    x = net.embedding(ids)
    q = pooled(x, prompt_mask)
    for layer in net.blocks:
        x = layer(x)
    z = net.norm(mx.take_along_axis(x, positions[:, :, None], axis=1))
    return z, q[:, None, :]


def cache(net, layout, guard):
    compute = mx.compile(lambda ids, mask, pos: features(net, ids, mask, pos))
    chunks = []
    for i in range(0, len(layout[0]), 8):
        guard()
        z, q = compute(*(mx.array(a[i : i + 8]) for a in layout[:3]))
        mx.eval(z, q)
        chunks.append((z, q))
    arrays = tuple(mx.concatenate(parts, axis=0) for parts in zip(*chunks, strict=True))
    mx.eval(*arrays)
    need(all(a.dtype == mx.float32 and mx.all(mx.isfinite(a)).item() for a in arrays), 'Bad frozen features')
    return (*arrays, *(mx.array(a) for a in layout[3:]))


def loss(layer, embedding, z, q, labels, weights):
    logits = embedding.as_linear(layer(z, q))
    ce = nn.losses.cross_entropy(logits, labels, reduction='none')
    return mx.mean(mx.sum(ce * weights, axis=1))


def generate(net, layer, prompts, limit, guard, stops):
    """Use exactly the decoder's prompt embeddings. Never update their mean during generation."""
    width = max(map(len, prompts))
    ids = mx.array([[0] * (width - len(p)) + p for p in prompts])
    q = pooled(net.embedding(ids), ids != 0)
    proxy = SimpleNamespace(
        config=net.config, embedding=net.embedding, blocks=net.blocks, norm=lambda h: layer(net.norm(h), q)
    )
    return decode(proxy, prompts, limit, guard, stops)
