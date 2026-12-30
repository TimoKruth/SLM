"""Bounded batches for a single joint model. Keep each response in input order."""

import numpy as np

from screening.prepare import need

from .decoding import decode
from .option_inference import select
from .options import encode_options, parse_options
from .reader_inference import route


def chunks(items, rows, positions):
    current = []
    for item in sorted(items, key=lambda x: len(x[1])):
        width = len(item[1])
        need(0 < width <= positions, 'Unbatchable input')
        if len(current) == rows or (len(current) + 1) * width > positions:
            yield current
            current = []
        current.append(item)
    if current:
        yield current


def pad(rows):
    x = np.zeros((len(rows), max(map(len, rows))), dtype=np.int32)
    for i, seq in enumerate(rows):
        x[i, : len(seq)] = seq
    return x


def rank(model, items):
    import mlx.core as mx

    inputs = []
    for _, encoded, _ in items:
        n = len(encoded.options)
        inputs.extend(encoded.ordered(order) for order in (range(n), list(reversed(range(n)))))
    seq, ends = zip(*inputs, strict=True)
    scores = model.rank(mx.array(pad(seq)), mx.array(list(ends))).tolist()
    for i, (index, _, parsed) in enumerate(items):
        n = len(parsed.answers)
        chosen = select([r[:n] for r in scores[2 * i : 2 * i + 2]], n, 'mean')
        yield index, parsed.answers[chosen]


def read_spans(model, items):
    import mlx.core as mx

    from .span_model import best_span

    ids = mx.array(pad([x[1] for x in items]))
    logits = np.asarray(mx.contiguous(model.read(ids, mx.array([x[2].first for x in items]))))
    for (index, seq, item), row in zip(items, logits, strict=True):
        yield index, item.answer(*best_span(item, row[:, : len(seq)]))


def batch(model, tok, questions, guard, limit=256):
    need(1 <= len(questions) <= 8 and 0 < limit <= 256, 'Invalid batch limits')
    result = [None] * len(questions)
    ranked, reading, free = [], [], []
    for i, q in enumerate(questions):
        guard()
        parsed = parse_options(q)
        options = encode_options(tok, parsed)
        if options:
            ranked.append((i, options, parsed))
        elif item := route(tok, q):
            reading.append((i, item.ids, item))
        else:
            ids = tok.encode('<bos><question>\n' + q + '\n<answer>\n').ids
            need(len(ids) + limit <= model.backbone.config.context, 'No room for completion')
            free.append((i, ids))
    for group, fn, method, positions in ((ranked, rank, 'option', 2048), (reading, read_spans, 'span', 4096)):
        for items in chunks(group, 8, positions):
            guard()
            for i, text in fn(model, items):
                tokens = len(tok.encode(text).ids)
                need(0 < tokens <= limit, 'Rendered answer exceeds limit')
                result[i] = dict(method=method, text=text, tokens=tokens, limited=False)
    if free:
        stops = {tok.token_to_id(t) for t in ('<eos>', '<bos>', '<pad>', '<question>')}
        for items in chunks(free, 8, 4096):
            guard()
            decoded = decode(model.backbone, [x[1] for x in items], limit, guard, stops)
            for (i, _), ids in zip(items, decoded, strict=True):
                result[i] = dict(
                    method='causal', text=tok.decode(ids), tokens=len(ids), limited=len(ids) == limit
                )
    guard()
    need(all(result), 'Incomplete batch')
    return result
