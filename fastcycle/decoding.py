"""Variable-length greedy batches. Keep each request's padding outside attention."""

import time
from statistics import median


def decode(model, prompts, steps, guard, stops=()):
    """Yield up to steps per row. Consumers use history before the first stop."""
    import mlx.core as mx
    import mlx.nn as nn

    if not prompts or not all(prompts) or steps <= 0:
        raise ValueError('Empty decode')
    width = max(map(len, prompts))
    if width + steps > model.config.context:
        raise ValueError('Batch exceeds context')
    pad = [width - len(p) for p in prompts]
    inputs = mx.array([[0] * n + p for n, p in zip(pad, prompts, strict=True)], dtype=mx.int32)
    left = mx.array(pad)[:, None, None, None]
    cache = []
    outputs = [[] for _ in prompts]
    done = set()
    for i in range(steps):
        guard()
        offset = width + i - 1 if i else 0
        batch, length = inputs.shape
        keys = mx.arange(width + i)[None, None, None, :]
        visible = keys >= left
        if not i:
            query = mx.arange(width)[None, None, :, None]
            # Padded queries can attend to themselves, avoiding all-masked softmax.
            visible = ((keys <= query) & visible) | (keys == query)
        mask = mx.where(visible, 0.0, -float('inf'))
        x = model.embedding(inputs)
        for j, block in enumerate(model.blocks):
            a = block.attn
            q, k, v = mx.split(a.qkv(block.norm1(x)), 3, axis=-1)
            q, k, v = [z.reshape(batch, length, a.heads, a.head_dim).transpose(0, 2, 1, 3) for z in (q, k, v)]
            q, k = a.rope(q, offset=offset), a.rope(k, offset=offset)
            if i:
                k = mx.concatenate([cache[j][0], k], axis=2)
                v = mx.concatenate([cache[j][1], v], axis=2)
                cache[j] = (k, v)
            else:
                cache.append((k, v))
            h = mx.fast.scaled_dot_product_attention(q, k, v, scale=a.head_dim**-0.5, mask=mask)
            x = x + a.out(h.transpose(0, 2, 1, 3).reshape(batch, length, -1))
            h = block.norm2(x)
            x = x + block.down(nn.silu(block.gate(h)) * block.up(h))
        logits = model.embedding.as_linear(model.norm(x[:, -1, :]))
        inputs = mx.argmax(logits, axis=-1)[:, None].astype(mx.int32)
        for j, (token,) in enumerate(inputs.tolist()):
            if token in stops:
                done.add(j)
            if j not in done:
                outputs[j].append(token)
        if len(done) == batch:
            break
    return outputs


def probe(model, tok, guard):
    import mlx.core as mx

    from slm.inference import cached_forward

    prompts = [
        tok.encode(
            '<bos><question>\nWhat is '
            + str(i)
            + ' plus '
            + str(10 * i)
            + '?'
            + ' Give the result.' * (i % 4)
            + '\n<answer>\n'
        ).ids
        for i in range(1, 9)
    ]

    def serial():
        result = []
        for prompt in prompts:
            row = []
            cache = None
            ids = prompt
            for _ in range(32):
                guard()
                logits, cache = cached_forward(model, mx.array([ids], dtype=mx.int32), cache)
                ids = [int(mx.argmax(logits[0, -1]).item())]
                row.extend(ids)
            result.append(row)
        return result

    def batched():
        return decode(model, prompts, 32, guard)

    reference = serial()
    batched()
    samples = {'serial': [], 'batched': []}
    matches = []
    for order in [(serial, batched), (batched, serial), (serial, batched)]:
        for fn in order:
            start = time.monotonic()
            result = fn()
            samples[fn.__name__].append(time.monotonic() - start)
            matches.append(sum(a == b for a, b in zip(result, reference, strict=True)))
    return dict(
        seconds=samples,
        identical_rows=matches,
        rows=8,
        steps=32,
        median_ratio=median(samples['serial']) / median(samples['batched']),
    )
