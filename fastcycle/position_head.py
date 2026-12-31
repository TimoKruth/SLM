"""One fixed input per answer step with per-decode counter lifetime."""

import numpy as np

from screening.prepare import need


def signs(dim=768):
    return np.random.default_rng(311270).choice([-1.0, 1.0], size=(16, dim)).astype(np.float32)


def create(position, dim=768, width=464):
    import mlx.core as mx
    import mlx.nn as nn

    from .field_weights import selector
    from .prompt_readout import rms
    from .scale_head import ScaledSelector

    if not position:
        return selector(True, dim, width)
    table = mx.array(signs(dim))

    class Relative(ScaledSelector):
        def __call__(self, z, fields, step=None):
            g = self.weights(fields[:, 0])
            q = mx.sum(g[:, :, None] * rms(fields[:, 1:]), axis=1)
            if z.ndim == 3:
                need(step is None and 1 <= z.shape[1] <= len(table), 'Invalid compact targets')
                pos = table[None, : z.shape[1]]
                q = q[:, None, :]
            else:
                need(z.ndim == 2 and type(step) is int and 0 <= step < len(table), 'Invalid answer step')
                pos = table[step]
            x = rms(rms(z) + 2 * rms(q) + pos)
            return z + nn.silu(x @ self.left) @ self.right

    return Relative(True, dim, width)


def bind(layer, fields, position):
    if not position:
        return lambda z: layer(z, fields)
    step = 0

    def apply(z):
        nonlocal step
        result = layer(z, fields, step)
        step += 1
        return result

    return apply
