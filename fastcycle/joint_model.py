"""One backbone, two small discriminative heads and the original tied LM output."""

import mlx.core as mx
import mlx.nn as nn

from slm.model import LanguageModel

from .align_worker import sparse_loss
from .option_model import loss_fn as choice_loss
from .span_model import encoder_block
from .span_model import loss_fn as reading_loss


class JointModel(nn.Module):
    def __init__(self, config, depth):
        super().__init__()
        self.backbone = LanguageModel(config)
        self.span = nn.Linear(config.dim, 2, bias=False)
        self.option = nn.Linear(config.dim, 1, bias=False)
        self.causal = config.layers - depth

    def features(self, ids):
        h = self.backbone.embedding(ids)
        mask = (ids != 0)[:, None, None, :]
        for i, block in enumerate(self.backbone.blocks):
            h = block(h) if i < self.causal else encoder_block(block, h, mask)
        return self.backbone.norm(h)

    def read(self, ids, first):
        logits = self.span(self.features(ids))
        valid = (ids != 0) & (mx.arange(ids.shape[1])[None, :] >= first[:, None])
        return mx.where(valid[:, :, None], logits, -1e9).transpose(0, 2, 1)

    def rank(self, ids, ends):
        h = self.features(ids)
        selected = mx.take_along_axis(h, mx.maximum(ends, 0)[:, :, None], axis=1)
        return mx.where(ends >= 0, self.option(selected).squeeze(-1), -1e9)


def span_objective(model, ids, labels):
    return reading_loss(model.read, ids, labels)


def option_objective(model, ids, labels):
    return choice_loss(model.rank, ids, labels)


def language_objective(model, *args):
    return sparse_loss(model.backbone, *args)


OBJECTIVES = {'span': span_objective, 'option': option_objective, 'language': language_objective}
