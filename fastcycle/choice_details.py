"""Describe two-order predictions without converting raw logit gaps into probabilities."""

from screening.prepare import need

from .option_inference import select


def describe(scores, count):
    need(2 <= count <= 8, 'Invalid number of choices')
    pick = select(scores, count, 'mean')
    aligned = [(a + b) / 2 for a, b in zip(*scores, strict=True)]
    order = sorted(range(count), key=lambda i: -aligned[i])
    return dict(
        selected=pick,
        runner_up=order[1],
        margin=aligned[pick] - aligned[order[1]],
        order_agrees=select(scores, count, 'forward') == select(scores, count, 'reverse'),
    )


def annotated(answer, model, tok, prompts, guard):
    """Observe the existing ranking calls, checking input alignment after length sorting."""
    from types import SimpleNamespace

    from .joint_batch import chunks
    from .options import encode_options, parse_options

    options = []
    for i, question in enumerate(prompts):
        parsed = parse_options(question)
        if encoded := encode_options(tok, parsed):
            options.append((i, encoded, parsed))
    groups = iter(chunks(options, 8, 2048))
    details = {}

    def rank(ids, ends):
        items = next(groups, None)
        need(items is not None, 'Unexpected ranking call')
        expected = []
        for _, encoded, _ in items:
            n = len(encoded.options)
            expected.extend(encoded.ordered(order) for order in (range(n), list(reversed(range(n)))))
        for (seq, positions), row, offset in zip(expected, ids.tolist(), ends.tolist(), strict=True):
            need(
                seq == row[: len(seq)] and not any(row[len(seq) :]) and positions == offset,
                'Ranking order drift',
            )
        values = model.rank(ids, ends)
        scores = values.tolist()
        for i, (index, _, parsed) in enumerate(items):
            count = len(parsed.texts)
            info = describe([r[:count] for r in scores[2 * i : 2 * i + 2]], count)
            details[index] = (info, parsed.answers[info['selected']])
        return values

    view = SimpleNamespace(backbone=model.backbone, read=model.read, rank=rank)
    rows = answer(view, tok, prompts, guard)
    need(next(groups, None) is None and len(rows) == len(prompts), 'Missing ranking calls')
    for i, row in enumerate(rows):
        need((row['method'] == 'option') == (i in details), 'Unexpected choice route')
        if i in details:
            info, expected = details[i]
            need(row['text'] == expected, 'Choice output drift')
            row['choice_details'] = info
    guard()
    return rows
