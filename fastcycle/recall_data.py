"""Reconstruct the original factual targets and matched adapter schedules."""

import random
from collections import Counter

import numpy as np

from benchmark_eval.storage import sha
from screening.prepare import encode, need
from tools.screen_report import read

from . import learning_data as data
from . import study_learning as first
from .align_data import loss_mask
from .learning_batches import table, unpack

SEEDS = [30125101, 30125102]
KINDS = ('blocked', 'spaced', 'varied')
HEADERS = (data.FACT_HEADER, 'What is the answer?\n\n', 'Answer briefly.\n\nQuestion: ', 'Question: ')
TEST = 'Give a brief answer.\n\n'
PASSES = 32
BATCH = 8
SIZE = 240


def recover(tok):
    need(sha(first.MANIFEST) == first.RECIPE['manifest'], 'Changed memory input')
    seed = data.SEEDS[0]
    meta = read(first.MANIFEST)
    need(
        sha(first.FOLDER / f'repeat-{seed}.npz') == meta['seeds'][str(seed)]['files']['repeat']['sha256']
        and sha(first.QUESTIONS) == meta['questions']
        and sha(first.ANSWERS) == meta['answers'],
        'Changed facts',
    )
    t = table('repeat', seed)
    facts = {}
    copies = Counter()
    for i, task in enumerate(data.schedule(seed)):
        if task != 'fact':
            continue
        for x in unpack(t, task, i)[0]:
            ids = x[x > 0].tolist()
            text = tok.decode(ids, skip_special_tokens=False)
            p, sep, answer = text.removeprefix('<bos><question>\n').partition('\n<answer>\n')
            a = answer.removesuffix('<eos>\n')
            need(sep and p.startswith(data.FACT_HEADER) and a and ids == encode(tok, p, a), 'Malformed fact')
            need(p not in facts or facts[p] == a, 'Ambiguous fact')
            facts[p] = a
            copies[p] += 1
    need(
        len(facts) == SIZE and set(copies.values()) == {8} and len(set(facts.values())) == SIZE,
        'Exposure drift',
    )
    qs = read(first.QUESTIONS)
    ys = read(first.ANSWERS)
    need(
        all(facts[q] == a for q, a in zip(qs[:96], ys[:96], strict=True))
        and not set(qs[96:192]).intersection(facts)
        and not set(ys[96:192]).intersection(facts.values()),
        'Probe drift',
    )
    prompts = qs[:96] + sorted(set(facts) - set(qs[:96]))
    changed = [TEST + p[len(data.FACT_HEADER) :] for p in prompts]
    need(changed[:96] == qs[192:], 'Instruction drift')
    answers = [facts[p] for p in prompts]
    return prompts + changed + qs[96:192], answers * 2 + ys[96:192]


def schedule(kind, seed):
    need(kind in KINDS and seed in SEEDS, 'Unknown intervention')
    rng = random.Random(seed)
    ids = list(range(SIZE))
    rng.shuffle(ids)
    groups = [ids[start : start + 40] for start in range(0, SIZE, 40)] if kind == 'blocked' else [ids]
    for group in groups:
        for epoch in range(PASSES):
            order = group.copy()
            rng.shuffle(order)
            for start in range(0, len(order), BATCH):
                yield order[start : start + BATCH], epoch % len(HEADERS) if kind == 'varied' else 0


def group_ids(seed):
    ids = list(range(SIZE))
    random.Random(seed).shuffle(ids)
    return [ids[i : i + 40] for i in range(0, SIZE, 40)]


def training_table(tok, qs, ys):
    items = []
    for header in HEADERS:
        rows = []
        for prompt, answer in zip(qs[:SIZE], ys[:SIZE], strict=True):
            ids = encode(tok, header + prompt[len(data.FACT_HEADER) :], answer)
            need(len(ids) <= 128 and not any(i == 0 for i in ids), 'Fact too long')
            rows.append((ids, loss_mask(ids, tok)))
        items.append(rows)
    return items


def batches(items, kind, seed):
    for indices, mode in schedule(kind, seed):
        x = np.zeros((BATCH, 128), dtype=np.int32)
        y = np.zeros_like(x)
        for j, index in enumerate(indices):
            ids, labels = items[mode][index]
            x[j, : len(ids)] = ids
            y[j, : len(labels)] = labels
        yield x, y, indices, mode
