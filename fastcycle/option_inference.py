"""Blind answer-set scoring and aggregation in the original display coordinates."""

import math

from screening.prepare import need

from .options import encode_options, parse_options


def parent_inputs(tok, question, parsed):
    prefix = '<bos><question>\n' + question + '\n<answer>\n'
    ids = tok.encode(prefix).ids
    examples = []
    for answer in parsed.answers:
        full = tok.encode(prefix + answer + '<eos>').ids
        need(full[: len(ids)] == ids and len(ids) < len(full) <= 1024, 'Invalid answer boundary')
        examples.append((ids, full[len(ids) :]))
    return examples


def score_parent(model, tok, question):
    from .select_worker import score_batch

    parsed = parse_options(question)
    examples = parent_inputs(tok, question, parsed)
    scores = score_batch(model, examples)
    return [[v / len(target) for v, (_, target) in zip(scores, examples, strict=True)]]


def score_ranker(model, tok, question):
    import mlx.core as mx

    item = encode_options(tok, parse_options(question))
    n = len(item.options)
    rows = [item.ordered(order) for order in (range(n), list(reversed(range(n))))]
    ids, ends = zip(*rows, strict=True)
    return model(mx.array(list(ids)), mx.array(list(ends)))[:, :n].tolist()


def select(scores, count, mode):
    need(
        len(scores) == (1 if mode == 'likelihood' else 2)
        and all(len(row) == count and all(math.isfinite(x) for x in row) for row in scores),
        'Invalid scores',
    )
    if mode == 'mean':
        values = [a + b for a, b in zip(*scores, strict=True)]
    else:
        values = scores[{'forward': 0, 'reverse': 1, 'likelihood': 0}[mode]]
    return max(range(count), key=values.__getitem__)
