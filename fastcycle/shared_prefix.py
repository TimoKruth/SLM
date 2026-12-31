"""Branch greedy continuations from an immutable, batch-local prompt cache."""

import mlx.core as mx
import mlx.nn as nn


def forward(net, ids, padding, prior=()):
    batch, length = ids.shape
    offset = prior[0][0].shape[2] if prior else 0
    if offset + length > net.config.context or (prior and (length != 1 or len(prior) != len(net.blocks))):
        raise ValueError('Bad prefix or context')
    keys = mx.arange(offset + length)[None, None, None, :]
    visible = keys >= padding
    if not prior:
        query = mx.arange(length)[None, None, :, None]
        visible = ((keys <= query) & visible) | (keys == query)
    mask = mx.where(visible, 0.0, -float('inf'))
    x = net.embedding(ids)
    cache = []
    for j, block in enumerate(net.blocks):
        a = block.attn
        q, k, v = mx.split(a.qkv(block.norm1(x)), 3, axis=-1)
        q, k, v = [z.reshape(batch, length, a.heads, a.head_dim).transpose(0, 2, 1, 3) for z in (q, k, v)]
        q, k = a.rope(q, offset=offset), a.rope(k, offset=offset)
        if prior:
            k = mx.concatenate([prior[j][0], k], axis=2)
            v = mx.concatenate([prior[j][1], v], axis=2)
        cache.append((k, v))
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=a.head_dim**-0.5, mask=mask)
        x = x + a.out(attn.transpose(0, 2, 1, 3).reshape(batch, length, -1))
        h = block.norm2(x)
        x = x + block.down(nn.silu(block.gate(h)) * block.up(h))
    return net.norm(x[:, -1, :]), tuple(cache)


def branch(net, heads, prompts, steps, guard, stops):
    """The heads are functions of normalized states. They cannot mutate cached keys or values."""
    if not prompts or not all(prompts) or steps <= 0 or not heads:
        raise ValueError('Incomplete batch')
    width = max(map(len, prompts))
    if width + steps > net.config.context:
        raise ValueError('Context exceeded')
    guard()
    pad = [width - len(p) for p in prompts]
    inputs = mx.array([[0] * n + p for n, p in zip(pad, prompts, strict=True)], dtype=mx.int32)
    padding = mx.array(pad)[:, None, None, None]
    z, prefix = forward(net, inputs, padding)
    mx.eval(z, prefix)
    answers = {}
    for name, head in heads.items():
        state, cache = z, prefix
        output = [[] for _ in prompts]
        done = set()
        for i in range(steps):
            guard()
            if i:
                state, cache = forward(net, inputs, padding, cache)
            logits = net.embedding.as_linear(head(state))
            inputs = mx.argmax(logits, axis=-1)[:, None].astype(mx.int32)
            for j, (token,) in enumerate(inputs.tolist()):
                if token in stops:
                    done.add(j)
                if j not in done:
                    output[j].append(token)
            if len(done) == len(prompts):
                break
        answers[name] = output
    return answers
