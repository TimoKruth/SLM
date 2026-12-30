"""Portable, weight-only representations of the local shared model."""

from screening.prepare import need

MODES = ('fp32', 'fp16', 'int8', 'int4')


def convert(model, mode):
    import mlx.core as mx
    import mlx.nn as nn

    need(mode in MODES, 'Unknown precision')
    if mode == 'fp16':
        # Keep embedding, norms and heads in FP32, including the activation
        # type required by the existing causal decoder's additive mask.
        for block in model.backbone.blocks:
            for layer in (block.attn.qkv, block.attn.out, block.gate, block.up, block.down):
                layer.set_dtype(mx.float16)
    elif mode in ('int4', 'int8'):
        nn.quantize(model.backbone, group_size=64, bits=int(mode[3:]), mode='affine')
    model.eval()
    return model


def restore(config, depth, mode, path):
    import mlx.core as mx

    from .joint_model import JointModel

    model = convert(JointModel(config, depth), mode)
    model.load_weights(str(path))
    mx.eval(model.parameters())
    return model
