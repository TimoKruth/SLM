"""One-pass span inference for free-form reading requests. No labels or alternative answers."""

from .span_data import passage

INSTRUCTIONS = {
    'Answer the question using the passage.',
    'Answer using a span from the passage in its original language.',
    'Answer using the background and situation.',
}


def route(tok, question):
    if question.partition('\n\n')[0] not in INSTRUCTIONS:
        return None
    return passage(tok, question)


def predict(model, item):
    import mlx.core as mx
    import numpy as np

    from .span_model import best_span

    logits = model(mx.array([item.ids]), mx.array([item.first]))
    start, end = best_span(item, np.asarray(logits[0]))
    return dict(start=start, end=end, generated=item.answer(start, end))
