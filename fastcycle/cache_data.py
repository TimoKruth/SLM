"""Fixed follow-up cohort and surface changes for the factual adapters."""

import random
import re
from collections import Counter

from benchmark_eval.tasks import normalized
from screening.prepare import encode, need
from tools.screen_report import read

from . import recall_data as prior
from . import study_learning as first
from .learning_batches import table, unpack
from .learning_data import FACT_HEADER, SEEDS, schedule

SEEDS_NEW = [30125201, 30125202]
HEADER = 'Respond with just the answer.\n\nQuestion: '
RULES = [
    ('what is ', 'Please identify what is '),
    ('what was ', 'Please identify what was '),
    ('who is ', 'Please identify who is '),
    ('who was ', 'Please identify who was '),
    ('who wrote ', 'Name the person who wrote '),
    ('who won ', 'Name the winner of '),
    ('who played ', 'Name the performer who played '),
    ('in which ', 'In what '),
    ('in what ', 'In which '),
]


def rewrite(question):
    if not question.endswith('?') or question.count('?') != 1 or '\n' in question:
        return None
    for prefix, replacement in RULES:
        if question.casefold().startswith(prefix):
            body = question[len(prefix) : -1].strip()
            if len(re.findall(r'\w+', body)) < 3:
                return None
            return prefix.strip(), replacement + body + ('?' if replacement.startswith('In ') else '.')
    return None


def cohort(tok):
    old, old_answers = prior.recover(tok)
    excluded = {normalized(p) for p in old}
    seen = {normalized(y) for y in old_answers}
    t = table('clean', SEEDS[0])
    items = []
    for i, task in enumerate(schedule(SEEDS[0])):
        if task != 'fact':
            continue
        for row in unpack(t, task, i)[0]:
            ids = row[row > 0].tolist()
            text = tok.decode(ids, skip_special_tokens=False)
            p, _, raw = text.removeprefix('<bos><question>\n').partition('\n<answer>\n')
            a = raw.removesuffix('<eos>\n')
            need(ids == encode(tok, p, a) and p.startswith(FACT_HEADER), 'Malformed record')
            question = p[len(FACT_HEADER) :]
            change = rewrite(question)
            if normalized(p) in excluded or normalized(a) in seen or not change:
                continue
            kind, altered = change
            if len(encode(tok, p, a)) <= 120:
                items.append((kind, question, altered, a))
    random.Random(30125200).shuffle(items)
    need(len(items) >= 240, 'Insufficient records')
    selected = items[:240]
    qs = [
        header + r[field]
        for header, field in [(FACT_HEADER, 1), (HEADER, 1), (FACT_HEADER, 2), (HEADER, 2)]
        for r in selected
    ]
    ys = [r[-1] for r in selected] * 4
    need(
        len(set(map(normalized, qs))) == 960
        and not excluded.intersection(map(normalized, qs))
        and len(set(map(normalized, ys))) == 240,
        'Overlapping questions or answers',
    )
    return (
        qs + read(first.QUESTIONS)[96:192],
        ys + read(first.ANSWERS)[96:192],
        Counter(r[0] for r in selected),
    )


def sequence(kind, seed):
    need(kind in ('fixed', 'varied', 'direct') and seed in SEEDS_NEW, 'Unexpected cache recipe')
    rng = random.Random(seed)
    ids = list(range(240))
    rng.shuffle(ids)
    for epoch in range(32):
        order = ids.copy()
        rng.shuffle(order)
        for start in range(0, 240, 8):
            yield order[start : start + 8], epoch % 4 if kind != 'fixed' else 0


def pack(items):
    import numpy as np

    ids = np.zeros((len(items), 240, 128), dtype=np.int32)
    labels = np.zeros_like(ids)
    for frame, rows in enumerate(items):
        need(len(rows) == 240, 'Missing training records')
        for i, (x, y) in enumerate(rows):
            ids[frame, i, : len(x)] = x
            labels[frame, i, : len(y)] = y
    return ids, labels


def batches(packed, kind, seed):
    ids, labels = packed
    for indices, frame in sequence(kind, seed):
        yield ids[frame, indices], labels[frame, indices], indices, frame
