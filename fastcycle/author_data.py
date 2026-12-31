"""Balanced author pairs. Only visible marker and question strings go to the generator."""

import random
from collections import Counter
from typing import NamedTuple

import numpy as np

from benchmark_eval.tasks import normalized
from screening.prepare import encode, need

from .align_data import loss_mask
from .fact_pool import words
from .study_readout import compact, prompt

FORMS = ('seen', 'new', 'changed')
SIZE = 96
WIDTH = 128


class Request(NamedTuple):
    marker: str
    a: str
    b: str

    def text(self):
        return f'Answer only item {self.marker}. Give a short factual answer.\n\nA. {self.a}\nB. {self.b}'


def select(pool):
    rng = random.Random(311220)
    candidates = pool.copy()
    rng.shuffle(candidates)
    chosen = []
    groups, questions, answers = set(), set(), set()
    bodies = []
    for row in candidates:
        target = ' ' + words(row['answer']) + ' '
        variants = {' ' + words(q) + ' ' for q in row['questions']}
        if (
            row['group'] in groups
            or not questions.isdisjoint(variants)
            or target in answers
            or any(target in text for text in bodies)
            or any(answer in text for answer in answers | {target} for text in variants)
        ):
            continue
        groups.add(row['group'])
        questions.update(variants)
        answers.add(target)
        bodies.extend(variants)
        chosen.append(row)
        if len(chosen) == 2 * SIZE:
            break
    need(len(chosen) == 2 * SIZE, 'Too few distinct author records')
    return chosen


def matching(round_id):
    order = list(range(SIZE))
    for _ in range(round_id):
        order = [0, order[-1], *order[1:-1]]
    return list(zip(order[: SIZE // 2], reversed(order[SIZE // 2 :]), strict=True))


def request(rows, index, other, second, changed=False):
    a = rows[index]['questions'][2 if changed else 0]
    b = rows[other]['questions'][2 if changed else 0]
    return Request('B', b, a) if second else Request('A', a, b)


def cases(rows, form):
    need(form in FORMS and len(rows) == SIZE, 'Bad pairing')
    for i, j in matching(0 if form == 'seen' else 2):
        for target, other in [(i, j), (j, i)]:
            for second in (False, True):
                yield request(rows, target, other, second, form == 'changed'), target, other


def training(rows):
    for k in (0, 1):
        partner = {a: b for i, j in matching(k) for a, b in [(i, j), (j, i)]}
        for second in (False, True):
            for i in range(SIZE):
                yield request(rows, i, partner[i], second), rows[i]['answer']


def layout(tok, rows):
    ids = np.zeros((4 * SIZE, WIDTH), dtype=np.int32)
    masks = np.zeros_like(ids)
    prompts = []
    requests = []
    for i, (r, a) in enumerate(training(rows)):
        x = encode(tok, r.text(), a)
        need(len(x) <= WIDTH and 0 not in x, 'Pair too long')
        ids[i, : len(x)] = x
        masks[i, : len(x)] = loss_mask(x, tok)
        prompts.append(prompt(tok, r.text()))
        requests.append(r)
    return compact(ids, masks, prompts), requests


def validate(tok, rows):
    packed, requests = layout(tok, rows)
    train = {normalized(r.text()) for r in requests}
    need(len(train) == 384, 'Training prompt collision')
    eval_sets = []
    for form in FORMS:
        examples = list(cases(rows, form))
        prompts = {normalized(r.text()) for r, _, _ in examples}
        need(
            len(prompts) == 192 and (prompts <= train if form == 'seen' else prompts.isdisjoint(train)),
            'Pair overlap',
        )
        need(all(prompts.isdisjoint(previous) for previous in eval_sets), 'Repeated condition')
        eval_sets.append(prompts)
        for i in range(0, len(examples), 4):
            chunk = examples[i : i + 4]
            for a, b in [(0, 2), (1, 3)]:
                x, t, _ = chunk[a]
                y, u, _ = chunk[b]
                need(
                    x.marker == y.marker
                    and t != u
                    and x.a == y.b
                    and x.b == y.a
                    and Counter(words(x.text()).split()) == Counter(words(y.text()).split()),
                    'Unbalanced swap',
                )
            for r, _, _ in chunk:
                need(len(prompt(tok, r.text())) + 16 <= 1024, 'Insufficient context')
    return dict(width=packed[-1].shape[1], targets=int(np.count_nonzero(packed[-1])), training=len(train))


def score(records, rows, form):
    hit = []
    swapped = stops = 0
    for result, (_, target, other) in zip(records, cases(rows, form), strict=True):
        limited = result['stop_reason'] == 'token_limit'
        need(
            result['method'] == 'causal'
            and 0 <= result['generated_tokens'] <= 16
            and limited == (result['generated_tokens'] == 16),
            'Invalid pair generation',
        )
        value = normalized(result['generated'])
        hit.append(int(not limited and value == normalized(rows[target]['answer'])))
        swapped += int(not limited and value == normalized(rows[other]['answer']))
        stops += int(limited)
    complete = [int(all(hit[i : i + 4])) for i in range(0, len(hit), 4)]
    return dict(tasks=len(hit), correct=sum(hit), other=swapped, cutoffs=stops, pairs=sum(complete)), complete
