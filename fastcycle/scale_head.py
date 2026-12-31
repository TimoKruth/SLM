"""Scale just the learned marker projection before its two-way softmax."""

import math

import mlx.core as mx

from .author_head import Selector
from .prompt_readout import rms


class ScaledSelector(Selector):
    def __init__(self, scaled, dim=768, width=464):
        super().__init__(True, dim, width)
        self.scaled = scaled

    def weights(self, marker):
        logits = rms(marker) @ self.gate
        if self.scaled:
            logits = logits / math.sqrt(marker.shape[-1])
        return mx.softmax(logits, axis=-1)
