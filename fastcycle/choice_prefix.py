"""Experimental two-order ranking with one question prefix per causal layer.

For a bounded batch of encoded questions, keep the first P tokens of each
question once and two independent suffixes. P is the shortest question prefix
in the batch. All bidirectional layers receive the ordinary full two-row input.
No persistent cache, model mutation or fallback to a different voting rule.
"""

import mlx.core as mx
import mlx.nn as nn

from .joint_batch import pad
from .options import LIMIT
from .span_model import encoder_block


def _expand(x, prefix):
    """Restore [forward 0, reverse 0, forward 1, reverse 1, ...] rows."""
    n, width, dim = x.shape
    suffix = (width - prefix) // 2
    return mx.concatenate(
        (mx.repeat(x[:, :prefix], 2, axis=0), x[:, prefix:].reshape(2 * n, suffix, dim)), axis=1
    )


def _fork(block, x, prefix, mask):
    n, width, dim = x.shape
    tail = (width - prefix) // 2
    attn = block.attn
    heads = attn.heads
    size = attn.head_dim
    scale = size**-0.5
    qkv = attn.qkv(block.norm1(x))
    # Neither option order can see tokens from the other branch. Apply RoPE
    # after splitting, so the two tails start at the very same position.
    q, k, v = [
        t.reshape(n, prefix, heads, size).transpose(0, 2, 1, 3) for t in mx.split(qkv[:, :prefix], 3, axis=-1)
    ]
    k = attn.rope(k)
    shared = mx.fast.scaled_dot_product_attention(attn.rope(q), k, v, scale=scale, mask='causal')
    tail_q, tail_k, tail_v = [
        t.reshape(2 * n, tail, heads, size).transpose(0, 2, 1, 3)
        for t in mx.split(qkv[:, prefix:], 3, axis=-1)
    ]
    keys = mx.concatenate((mx.repeat(k, 2, axis=0), attn.rope(tail_k, offset=prefix)), axis=2)
    values = mx.concatenate((mx.repeat(v, 2, axis=0), tail_v), axis=2)
    branches = mx.fast.scaled_dot_product_attention(
        attn.rope(tail_q, offset=prefix), keys, values, scale=scale, mask=mask
    )
    out = mx.concatenate(
        (
            shared.transpose(0, 2, 1, 3).reshape(n, prefix, dim),
            branches.transpose(0, 2, 1, 3).reshape(n, 2 * tail, dim),
        ),
        axis=1,
    )
    x = x + attn.out(out)
    h = block.norm2(x)
    return x + block.down(nn.silu(block.gate(h)) * block.up(h))


def rank(model, items, guard):
    """Return scores for both orders in original option coordinates, shape (2N, 8)."""
    guard()
    if not 1 <= len(items) <= 8:
        raise ValueError('Expected one to eight encoded questions')
    net = model.backbone
    if not 0 < model.causal <= len(net.blocks):
        raise ValueError('Expected a causal lower stack')
    width = max(map(len, items))
    if width > net.config.context or width * len(items) > 2048:
        raise ValueError('Ranking batch exceeds context or position budget')
    rows, ends = [], []
    for item in items:
        count = len(item.options)
        if not item.prefix or not 2 <= count <= LIMIT or any(len(opt) < 2 for opt in item.options):
            raise ValueError('Malformed question or choices')
        for order in (range(count), range(count - 1, -1, -1)):
            seq, offsets = item.ordered(order)
            if any(type(t) is not int or not 0 < t < net.config.vocab_size for t in seq):
                raise ValueError('Invalid token')
            rows.append(seq)
            ends.append(offsets)

    prefix = min(len(item.prefix) for item in items)
    ids = mx.array(pad(rows))
    positions = mx.arange(width)
    mask = positions[None, :] <= positions[prefix:, None]
    combined = mx.concatenate([ids[::2], ids[1::2, prefix:]], axis=1)
    x = net.embedding(combined)
    for block in net.blocks[: model.causal]:
        guard()
        x = _fork(block, x, prefix, mask)
    x = _expand(x, prefix)
    visible = (ids != 0)[:, None, None, :]
    for block in net.blocks[model.causal :]:
        guard()
        x = encoder_block(block, x, visible)
    offsets = mx.array(ends)
    selected = mx.take_along_axis(net.norm(x), mx.maximum(offsets, 0)[:, :, None], axis=1)
    scores = mx.where(offsets >= 0, model.option(selected).squeeze(-1), -1e9)
    valid = mx.all(mx.isfinite(scores))
    mx.eval(scores, valid)
    guard()
    if not valid.item():
        raise ValueError('Nonfinite choice scores')
    return scores
