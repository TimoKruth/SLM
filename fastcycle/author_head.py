"""Slot pooling from visible question embeddings and a learned marker projection."""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn

from screening.prepare import need

from .decoding import decode
from .joint_batch import pad
from .prompt_readout import Readout, pooled, rms


class Selector(Readout):
    def __init__(self, learned, dim=768, width=464):
        super().__init__(False, dim, width)
        if learned:
            self.gate = mx.zeros((dim, 2))

    def weights(self, marker):
        if 'gate' in self:
            return mx.softmax(rms(marker) @ self.gate, axis=-1)
        return mx.full((marker.shape[0], 2), 0.5)

    def __call__(self, z, fields):
        g = self.weights(fields[:, 0])
        q = mx.sum(g[:, :, None] * rms(fields[:, 1:]), axis=1)
        if z.ndim == 3:
            q = q[:, None, :]
        x = rms(rms(z) + rms(q))
        return z + nn.silu(x @ self.left) @ self.right


def encode_fields(net, tok, requests):
    flat = [tok.encode(field).ids for r in requests for field in r]
    need(all(seq and 0 not in seq for seq in flat), 'Empty request field')
    ids = mx.array(pad(flat))
    return pooled(net.embedding(ids), ids != 0).reshape(len(requests), 3, -1)


def generate(net, tok, layer, requests, ids, guard, stops):
    fields = encode_fields(net, tok, requests)
    proxy = SimpleNamespace(
        config=net.config,
        embedding=net.embedding,
        blocks=net.blocks,
        norm=lambda h: layer(net.norm(h), fields),
    )
    return decode(proxy, ids, 16, guard, stops)
