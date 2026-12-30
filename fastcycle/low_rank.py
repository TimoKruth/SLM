"""Small residual projections for open answers. The joint checkpoint stays frozen."""

import math

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from screening.prepare import need


class Residual(nn.Module):
    def __init__(self, layer, rank):
        super().__init__()
        self.base = layer
        output, width = layer.weight.shape
        self.left = mx.random.normal((width, rank)) / math.sqrt(width)
        self.right = mx.zeros((rank, output))

    def __call__(self, x):
        return self.base(x) + (x @ self.left) @ self.right


def attach(backbone, depth=6, rank=16):
    need(0 < depth <= len(backbone.blocks) and rank > 0, 'Invalid low-rank settings')
    backbone.freeze()
    for block in backbone.blocks[-depth:]:
        block.attn.qkv = Residual(block.attn.qkv, rank)
        block.attn.out = Residual(block.attn.out, rank)
        block.down = Residual(block.down, rank)
    params = tree_flatten(backbone.trainable_parameters())
    need(
        len(params) == 6 * depth and all(k.endswith(('.left', '.right')) for k, _ in params),
        'Unfrozen backbone',
    )
    return sum(v.size for _, v in params)


def save(backbone, path):
    mx.save_safetensors(str(path), dict(tree_flatten(backbone.trainable_parameters())))


def load(backbone, path):
    tensors = mx.load(str(path))
    expected = dict(tree_flatten(backbone.trainable_parameters()))
    need(
        set(tensors) == set(expected)
        and all(tensors[k].shape == v.shape and tensors[k].dtype == v.dtype for k, v in expected.items()),
        'Invalid adapter',
    )
    backbone.load_weights(list(tensors.items()), strict=False)
