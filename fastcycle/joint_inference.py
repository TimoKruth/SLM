"""Use only the visible question to select a head. Keep generation available for every input."""

import time

from screening.prepare import need

from .align_worker import greedy_generate
from .option_inference import score_ranker, select
from .options import encode_options, parse_options
from .reader_inference import predict, route
from .span_data import MAX_LENGTH


def method(tok, question):
    if encode_options(tok, parse_options(question)):
        return 'option'
    if route(tok, question):
        return 'span'
    return 'causal'


def answer(model, tok, question, limit, deadline, routed=True):
    start = time.monotonic()
    path = method(tok, question) if routed else 'causal'
    if path == 'option':
        options = parse_options(question)
        scores = score_ranker(model.rank, tok, question)
        value = options.answers[select(scores, len(options.answers), 'mean')]
        row = dict(generated=value, scores=scores)
    elif path == 'span':
        row = predict(model.read, route(tok, question))
    else:
        row = greedy_generate(model.backbone, tok, question, limit, deadline)
    if path != 'causal':
        length = len(tok.encode(row['generated']).ids)
        need(0 < length <= limit, 'Rendered answer exceeds token budget')
        row.update(
            generated_tokens=length,
            token_budget=limit,
            stop_reason=path,
            first_token_seconds=time.monotonic() - start,
        )
    need(time.time() < deadline, 'Task deadline')
    return dict(row, method=path, seconds=time.monotonic() - start)


def validate(tok, question, row, limit, routed):
    path = method(tok, question) if routed else 'causal'
    need(
        row['method'] == path
        and 0 <= row['first_token_seconds'] <= row['seconds']
        and 0 <= row['generated_tokens'] <= row['token_budget'] == limit,
        'Answer policy mismatch',
    )
    if path == 'causal':
        need(
            row['stop_reason'] == ('token_limit' if row['generated_tokens'] == limit else 'special_token'),
            'Invalid causal stop',
        )
        return
    if path == 'option':
        options = parse_options(question)
        expected = options.answers[select(row['scores'], len(options.answers), 'mean')]
    else:
        start, end = row['start'], row['end']
        need(0 <= end - start < MAX_LENGTH, 'Span too long')
        expected = route(tok, question).answer(start, end)
    need(
        expected.strip()
        and expected == row['generated']
        and row['stop_reason'] == path
        and len(tok.encode(expected).ids) == row['generated_tokens'],
        'Invalid rendered answer',
    )
