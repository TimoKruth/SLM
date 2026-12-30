"""Bounded offline inference. Sort within a window and release completed cache rows."""

from screening.prepare import need

from .decoding import decode
from .joint_batch import chunks, rank, read_spans
from .options import encode_options, parse_options
from .reader_inference import route

WINDOW = 128


def active_decode(model, prompts, steps, guard, stops):
    """Left-pad once, then retain only unfinished sequences at each greedy step."""
    import mlx.core as mx
    import mlx.nn as nn

    need(prompts and all(prompts) and steps > 0, 'Empty decode')
    width = max(map(len, prompts))
    need(width + steps <= model.config.context, 'Batch exceeds context')
    padding = [width - len(p) for p in prompts]
    inputs = mx.array([[0] * n + p for n, p in zip(padding, prompts, strict=True)], dtype=mx.int32)
    left = mx.array(padding)[:, None, None, None]
    cache = []
    outputs = [[] for _ in prompts]
    live = list(range(len(prompts)))
    for i in range(steps):
        guard()
        offset = width + i - 1 if i else 0
        batch, length = inputs.shape
        keys = mx.arange(width + i)[None, None, None, :]
        visible = keys >= left
        if not i:
            query = mx.arange(width)[None, None, :, None]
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
        keep = []
        for j, (token,) in enumerate(inputs.tolist()):
            if token not in stops:
                keep.append(j)
                outputs[live[j]].append(token)
        if not keep or i + 1 == steps:
            break
        if len(keep) < batch:
            # Cache offsets stay absolute. Reindex padding and all layers together.
            live = [live[j] for j in keep]
            indices = mx.array(keep)
            inputs = mx.take(inputs, indices, axis=0)
            left = mx.take(left, indices, axis=0)
            cache = [(mx.take(k, indices, axis=0), mx.take(v, indices, axis=0)) for k, v in cache]
    return outputs


def packed(model, tok, questions, guard, limit=256, *, release=True):
    """Answer one short look-ahead window without changing the order returned."""
    need(1 <= len(questions) <= WINDOW and 0 < limit <= 256, 'Invalid window')
    results = [None] * len(questions)
    ranked, reading, free = [], [], []
    for i, question in enumerate(questions):
        guard()
        parsed = parse_options(question)
        if option := encode_options(tok, parsed):
            ranked.append((i, option, parsed))
        elif span := route(tok, question):
            reading.append((i, span.ids, span))
        else:
            ids = tok.encode('<bos><question>\n' + question + '\n<answer>\n').ids
            need(len(ids) + limit <= model.backbone.config.context, 'No room for completion')
            free.append((i, ids))
    for group, fn, method, positions in ((ranked, rank, 'option', 2048), (reading, read_spans, 'span', 4096)):
        for items in chunks(group, 8, positions):
            guard()
            for index, text in fn(model, items):
                tokens = len(tok.encode(text).ids)
                need(0 < tokens <= limit, 'Rendered answer exceeds limit')
                results[index] = dict(method=method, text=text, tokens=tokens, limited=False)
    if free:
        stops = {tok.token_to_id(t) for t in ('<eos>', '<bos>', '<pad>', '<question>')}
        generate = active_decode if release else decode
        for items in chunks(free, 8, 4096):
            guard()
            outputs = generate(model.backbone, [x[1] for x in items], limit, guard, stops)
            for (index, _), ids in zip(items, outputs, strict=True):
                results[index] = dict(
                    method='causal', text=tok.decode(ids), tokens=len(ids), limited=len(ids) == limit
                )
    guard()
    need(all(results), 'Incomplete window')
    return results
