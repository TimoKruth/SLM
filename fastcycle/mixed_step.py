"""Opt-in BF16 backbone for future MLX training trials with FP32 optimizer state."""

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map

from .joint_worker import make_step


class _Logits:
    """Only expose the forward paths used by the language and ranking losses."""

    def __init__(self, model):
        self.model = model

    def backbone(self, x):
        return self.model.backbone(x).astype(mx.float32)

    def rank(self, x, ends):
        return self.model.rank(x, ends).astype(mx.float32)


def mixed_objective(objective):
    def forward(model, *args):
        # Cast inside the differentiated graph. Restoring the master tensors
        # before AdamW runs keeps moments, updates and saved parameters FP32.
        master = model.backbone.parameters()
        try:
            model.backbone.update(tree_map(lambda x: x.astype(mx.bfloat16), master))
            return objective(_Logits(model), *args)
        finally:
            model.backbone.update(master)

    return forward


def make_mixed_step(model, opt, objective):
    for name, value in tree_flatten(model.parameters()):
        if value.dtype != mx.float32:
            raise ValueError(f'Expected FP32 master weight for {name}')
    for name, value in tree_flatten(opt.state):
        if (
            isinstance(value, mx.array)
            and mx.issubdtype(value.dtype, mx.floating)
            and value.dtype != mx.float32
        ):
            raise ValueError(f'Expected FP32 optimizer state for {name}')
    return make_step(model, opt, mixed_objective(objective))
