"""Read one scalar per visible answer, with shared backbone and projection."""

import mlx.core as mx
import mlx.nn as nn

from slm.model import LanguageModel

from .span_model import encoder_block


class Ranker(nn.Module):
    def __init__(self, config, depth):
        super().__init__()
        self.backbone = LanguageModel(config)
        self.causal = config.layers - depth
        self.head = nn.Linear(config.dim, 1, bias=False)

    def __call__(self, ids, ends):
        h = self.backbone.embedding(ids)
        mask = (ids != 0)[:, None, None, :]
        for i, block in enumerate(self.backbone.blocks):
            h = block(h) if i < self.causal else encoder_block(block, h, mask)
        selected = mx.take_along_axis(h, mx.maximum(ends, 0)[:, :, None], axis=1)
        logits = self.head(self.backbone.norm(selected)).squeeze(-1)
        return mx.where(ends >= 0, logits, -1e9)


def loss_fn(model, ids, labels):
    return nn.losses.cross_entropy(model(ids, labels[:, 1:]), labels[:, 0], reduction='mean')
