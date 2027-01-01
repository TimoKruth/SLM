"""A fresh target set, one-use background examples and disjoint control questions."""

import random
from collections import Counter, defaultdict

import numpy as np

from benchmark_eval.tasks import normalized
from screening.prepare import encode, need
from tools.screen_report import read

from . import clues_data as base
from . import retired_clues, retired_matched
from .adapter_panel import SPLITS
from .align_data import loss_mask
from .scratch_data import excluded
from .study_clues import RUN as PREVIOUS

SIZE = 96
EXTRA = SIZE * base.PASSES
DEV = 256
SEEDS = [27010201, 27010202, 27010203]
PANELS = ('first', 'second', 'reserved', 'development')


def inventory(tok):
    retired, practice = retired_clues.exclusions()
    groups, prompts, _ = retired
    old, answers = base.previous(tok)
    prompts.update(old)
    excluded_answers = set(map(base.key, answers)) | {
        base.key(r['answer']) for r in read(PREVIOUS / 'training.json')
    }
    counts = Counter()
    for r in base.records('confirmation.jsonl'):
        need(r['split'] == 'confirmation', 'Invalid holdout')
        counts['confirmation'] += 1
        groups.add(r['group'])
        prompts.add(normalized(r['prompt']))
    frame = []
    split = {}
    refs = defaultdict(set)
    for r in base.records('records.jsonl'):
        counts[r['split']] += 1
        if r['source'] == 'triviaqa':
            frame.append(r)
            refs[base.key(r['prompt'])].add(base.key(r['answer']))
            for field in (r['group'], normalized(r['prompt'])):
                if split.setdefault(field, r['split']) != r['split']:
                    split[field] = 'mixed'
    need(counts == SPLITS, 'Incomplete scan')

    def siblings():
        for r in base.records('records.jsonl'):
            g, p = r['group'], normalized(r['prompt'])
            if g in split or p in split:
                for field in (g, p):
                    if field in split and split[field] != r['split']:
                        split[field] = 'mixed'
                        groups.add(g)
                yield r

    blocked = excluded(siblings(), retired, retired_matched.exclusions(), practice)
    pool = defaultdict(list)
    dev = []
    seen = set()
    removed = Counter()
    for r in frame:
        p, g, a = r['prompt'], r['group'], r['answer']
        k = base.key(p)
        if (
            g in blocked
            or split[g] == 'mixed'
            or split[normalized(p)] == 'mixed'
            or base.key(a) in excluded_answers
        ):
            removed['blocked'] += 1
        elif k in seen or len(refs[k]) > 1:
            removed['conflict_or_duplicate'] += 1
        elif reason := base.eligible(tok, r):
            removed[reason] += 1
        else:
            seen.add(k)
            (pool[a] if r['split'] == 'train' else dev).append((g, p, a))
    return pool, dev, dict(scanned=counts, candidates=len(frame), removed=removed, eligible=len(seen))


def draw(tok):
    pool, dev, coverage = inventory(tok)
    rng = random.Random(27010200)
    chosen = []
    extra = []
    used = set()
    answers = set()
    keys = sorted(pool)
    rng.shuffle(keys)
    for a in keys:
        rng.shuffle(pool[a])
        choices = {}
        for g, p, _ in pool[a]:
            if g not in used:
                choices.setdefault(g, (g, p, a))
        if base.key(a) not in answers and len(choices) >= 3:
            triple = list(choices.values())[:3]
            chosen.append(triple)
            used.update(g for g, _, _ in triple)
            answers.add(base.key(a))
        if len(chosen) == SIZE:
            break
    rng.shuffle(keys)
    for a in keys:
        if base.key(a) in answers:
            continue
        if item := next((r for r in pool[a] if r[0] not in used), None):
            extra.append(item)
            used.add(item[0])
            answers.add(base.key(a))
        if len(extra) == EXTRA:
            break
    rng.shuffle(dev)
    controls = []
    for g, p, a in dev:
        if g not in used and base.key(a) not in answers:
            controls.append((g, p, a))
            used.add(g)
        if len(controls) == DEV:
            break
    need((len(chosen), len(extra), len(controls)) == (SIZE, EXTRA, DEV), 'Insufficient coverage')
    tests = [item for part in zip(*chosen, strict=True) for item in part] + controls
    train = tests[: 2 * SIZE] + extra
    retired = [(g, p) for g, p, _ in tests + extra]
    need(len(retired) == len(used) == len({base.key(p) for g, p in retired}), 'Overlap')
    coverage.update(
        retired=len(retired), answers=len(answers), controls=len(controls), targets=SIZE, background=EXTRA
    )
    return dict(
        training=[[p, a] for _, p, a in train],
        requests=[p for _, p, _ in tests],
        labels=[a for _, _, a in tests],
        retire=retired,
    ), coverage


def schedule(seed):
    need(seed in SEEDS, 'Bad seed')
    rng = random.Random(seed)
    other = rng.sample(range(2 * SIZE, 2 * SIZE + EXTRA), EXTRA)
    for epoch in range(base.PASSES):
        slots = rng.sample(range(SIZE), SIZE)
        for j in range(0, SIZE, 4):
            k = epoch * SIZE + j
            yield [n + (epoch % 2) * SIZE for n in slots[j : j + 4]] + other[k : k + 4]


def pack(tok, rows):
    need(len(rows) == SIZE * 2 + EXTRA, 'Missing inputs')
    ids = np.zeros((len(rows), base.WIDTH), dtype=np.int32)
    mask = np.zeros_like(ids)
    for i, (p, a) in enumerate(rows):
        x = encode(tok, p, a)
        ids[i, : len(x)] = x
        mask[i, : len(x)] = loss_mask(x, tok)
    return ids, mask


def supervision(mask, mixed):
    active = mask.copy()
    if not mixed:
        active[2 * SIZE :] = 0
    return active
