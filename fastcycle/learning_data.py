"""Construct matched training slots and closed-book recall probes from original train only."""

import json
import random
import re
from collections import Counter, defaultdict

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import normalized
from screening.prepare import encode, need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import long_data
from .align_data import loss_mask
from .long_panel import grams
from .options import encode_options, parse_options
from .study_joint import parent

SEEDS = [30125001, 30125002]
UPDATES = 3200
BLOCK = ['option'] * 10 + ['span'] * 4 + ['language'] * 3 + ['fact'] * 3
NAMES = ['raw', 'clean', 'ordered', 'repeat']
ROOT_DATA = ROOT / 'runs/learning-input-v2-2026-12-30'
EXCLUDE = ROOT / 'runs/long197-input-2026-12-30/external/requests.json'
EXCLUSION_HASH = '1ead9f5e4071145cfb7eda4a877494f42a58e68b1bd6afcb79b884813fbdea5f'
RELATIVE = re.compile(
    r'\b(?:all|none|both|either|neither) (?:of )?(?:the )?(?:above|below|preceding|following|other (?:answers|choices|options))\b|\b[A-H] (?:and|or) [A-H]\b',
    re.I,
)
FACT_HEADER = 'Answer this factual question with a short answer.\n\nQuestion: '


def schedule(seed):
    rng = random.Random(seed)
    return [task for _ in range(UPDATES // len(BLOCK)) for task in rng.sample(BLOCK, len(BLOCK))]


def exclusions():
    need(sha(EXCLUDE) == EXCLUSION_HASH, 'Changed retired list')
    prompts = read(EXCLUDE)
    need(len(prompts) == 768, 'Incomplete exclusion list')
    return {g for p in prompts for g in grams(parse_options(p).stem.partition('Question: ')[2])}


def quality(parsed):
    if any(RELATIVE.search(t) for t in parsed.texts):
        return 'position_dependent'
    if any(not re.search(r'\w', t) for t in parsed.texts):
        return 'empty_content'
    if len(set(re.sub(r'\W', '', t.casefold()) for t in parsed.texts)) < len(parsed.texts):
        return 'punctuation_collision'
    return ''


def fact(tok, p, a):
    if not p.startswith(FACT_HEADER) or not a or '\n' in a or len(tok.encode(a).ids) > 8:
        return None
    ids = encode(tok, p, a)
    if (
        len(ids) > 192
        or not normalized(a)
        or ' ' + normalized(a) + ' ' in ' ' + normalized(p[len(FACT_HEADER) :]) + ' '
    ):
        return None
    return (ids, loss_mask(ids, tok))


def collect(tok):
    blocked = exclusions()
    counts = Counter()
    pool = defaultdict(list)
    facts = []
    answers = defaultdict(set)
    for src, p, a, group in long_data.reservoir():
        if not blocked.isdisjoint(grams(p)):
            counts['retired_overlap'] += 1
            continue
        if src == 'triviaqa':
            if v := fact(tok, p, a):
                facts.append((p, a, group, *v))
            continue
        key = normalized(p)
        if src in long_data.ROUTES['option']:
            item = parse_options(p)
            if item and (y := item.target(a)) is not None and (x := encode_options(tok, item)):
                stem = normalized(item.stem)
                canonical = (stem, tuple(sorted(map(normalized, item.texts))))
                answers[canonical].add(normalized(item.texts[y]))
                w = next(w for w in long_data.WIDTHS if len(x) <= w)
                pool['option', src, w].append((x, y, group, key, quality(item), canonical))
            else:
                counts['unusable_option'] += 1
        if src in long_data.ROUTES['span']:
            passage = long_data.span_data.passage(tok, p)
            if passage and a.strip() == a and a and '\n' not in a and (matches := passage.labels(a)):
                w = next(w for w in long_data.WIDTHS if len(passage.ids) <= w)
                y = [passage.first] + [v for pair in matches for v in pair]
                pool['span', src, w].append(
                    (passage.ids, y, group, key, 'multiple_spans' if len(matches) > 1 else '', None)
                )
        if src in long_data.ROUTES['language'] and (text := long_data.short(dict(source=src, answer=a))):
            ids = encode(tok, p, text)
            if len(ids) <= 192:
                pool['language', src, 192].append((ids, loss_mask(ids, tok), group, key, '', None))
    return pool, facts, answers, counts


def curate(pool, answers, counts):
    clean = defaultdict(list)
    seen = set()
    for slot, items in pool.items():
        for item in items:
            _, _, group, key, reason, canonical = item
            unique = (slot[0], slot[1], canonical or key)
            if canonical and len(answers[canonical]) != 1:
                reason = 'ambiguous_target'
            if not reason and unique in seen:
                reason = 'duplicate'
            if reason:
                counts[reason] += 1
                continue
            seen.add(unique)
            clean[slot].append(item)
    return clean


def choose_facts(facts):
    rng = random.Random(30125000)
    rng.shuffle(facts)
    seen = set()
    selected = []
    for row in facts:
        p, a, group, *_ = row
        keys = {('prompt', normalized(p)), ('answer', normalized(a)), ('group', group)}
        if not seen.isdisjoint(keys):
            continue
        selected.append(row)
        seen.update(keys)
        if len(selected) == 2160:
            return selected
    raise ValueError('Not enough distinct facts')


def draw_slots(pool, clean, seed):
    from slm.breadth import BENCHMARK47_FAMILIES, sampling_weights

    rng = random.Random(seed + 1)
    slots = {}
    for task in ('option', 'span', 'language'):
        keys = sorted(k for k in clean if k[0] == task and clean[k])
        totals = Counter()
        for k in keys:
            totals[k[1]] += len(pool[k])
        expected = set(long_data.ROUTES[task]) - {'triviaqa'}
        need(set(totals) == expected, 'Missing source for ' + task)
        mass = sampling_weights(sorted(totals), families=BENCHMARK47_FAMILIES)
        slots[task] = keys, [mass[k[1]] * len(pool[k]) / totals[k[1]] for k in keys]
    for task in schedule(seed):
        if task == 'fact':
            yield [('fact', 'triviaqa', 192)] * 4
            continue
        keys, weights = slots[task]
        w = rng.choices(keys, weights)[0][2]
        yield rng.choices(
            keys, [v if k[2] == w else 0 for k, v in zip(keys, weights, strict=True)], k=max(1, 768 // w)
        )


def sampler(items, rng, balanced):
    """Shuffle queues, interleaving groups and categorical labels in curated batches."""
    while True:
        rows = items.copy()
        rng.shuffle(rows)
        if not balanced:
            yield from rows
            continue
        groups = defaultdict(list)
        for row in rows:
            groups[row[2]].append(row)
        while groups:
            layer = [g.pop() for g in groups.values()]
            groups = {k: v for k, v in groups.items() if v}
            buckets = defaultdict(list)
            for row in layer:
                buckets[row[1] if isinstance(row[1], int) else 0].append(row)
            while buckets:
                keys = list(buckets)
                rng.shuffle(keys)
                for k in keys:
                    yield buckets[k].pop()
                    if not buckets[k]:
                        del buckets[k]


def arrays():
    return dict(
        ids=np.zeros((UPDATES, 1024), dtype=np.uint16),
        labels=np.full((UPDATES, 6, 192), -1, dtype=np.int32),
        widths=np.empty(UPDATES, dtype=np.int32),
    )


def write_row(data, i, j, w, task, x, y, rng):
    if task == 'option':
        order = list(range(len(x.options)))
        rng.shuffle(order)
        x, ends = x.ordered(order)
        y = [y, *ends]
    if task in ('language', 'fact'):
        data['labels'][i, j] = 0
    data['widths'][i] = w
    data['ids'][i, j * w : j * w + len(x)] = x
    data['labels'][i, j, : len(y)] = y


def build_seed(folder, seed, pool, clean, facts):
    rng = random.Random(seed + 2)
    queue_seeds = {k: rng.getrandbits(64) for k in sorted(clean)}
    streams = {
        kind: {k: sampler(table[k], random.Random(queue_seeds[k]), kind == 'clean') for k in sorted(clean)}
        for kind, table in [('raw', pool), ('clean', clean)]
    }
    data = {name: arrays() for name in ('raw', 'clean', 'repeat')}
    counts = defaultdict(Counter)
    distinct = defaultdict(set)
    groups = defaultdict(set)
    single_order = list(range(1920))
    rng.shuffle(single_order)
    fact_order = []
    for _ in range(8):
        order = list(range(240))
        rng.shuffle(order)
        fact_order.extend(order)
    n = 0
    for i, slots in enumerate(draw_slots(pool, clean, seed)):
        for j, k in enumerate(slots):
            task, src, w = k
            counts[task][src] += 1
            if task == 'fact':
                for name, index in [
                    ('raw', single_order[n]),
                    ('clean', single_order[n]),
                    ('repeat', fact_order[n]),
                ]:
                    p, _, g, x, y = facts[index]
                    write_row(data[name], i, j, w, task, x, y, rng)
                    distinct[name, task].add(p)
                    groups[name, task].add(g)
                n += 1
                continue
            permutation = rng.getrandbits(64)
            for name in ('raw', 'clean'):
                x, y, g, key, _, _ = next(streams[name][k])
                write_row(data[name], i, j, w, task, x, y, random.Random(permutation))
                distinct[name, task].add(key)
                groups[name, task].add(g)
        if slots[0][0] != 'fact':
            for field in data['clean']:
                data['repeat'][field][i] = data['clean'][field][i]
    need(n == 1920, 'Fact count mismatch')
    info = {}
    for name, records in data.items():
        path = folder / f'{name}-{seed}.npz'
        np.savez(path, **records)

        def origin(task):
            return 'clean' if name == 'repeat' and task != 'fact' else name

        info[name] = dict(
            sha256=sha(path),
            distinct={t: len(distinct[origin(t), t]) for t in counts},
            groups={t: len(groups[origin(t), t]) for t in counts},
        )
    return dict(draws=counts, files=info)


def build(folder):
    folder.mkdir(mode=0o700, exist_ok=False)
    tok = load_tokenizer(parent())
    pool, facts, answers, counts = collect(tok)
    clean = curate(pool, answers, counts)
    selected = choose_facts(facts)
    probe = selected[:96] + selected[1920:2016]
    questions = [p for p, *_ in probe] + [
        'Give a brief answer.\n\n' + p[len(FACT_HEADER) :] for p, *_ in probe[:96]
    ]
    write(folder / 'recall.json', questions)
    write(folder / 'answers.json', [a for _, a, *_ in probe] + [a for _, a, *_ in probe[:96]])
    stats = dict(
        filters=counts,
        raw=sum(map(len, pool.values())),
        clean=sum(map(len, clean.values())),
        facts=len(facts),
        seeds={str(s): build_seed(folder, s, pool, clean, selected) for s in SEEDS},
        questions=sha(folder / 'recall.json'),
        answers=sha(folder / 'answers.json'),
        sampler=sha(__file__),
    )
    write(folder / 'manifest.json', stats)
    return stats


if __name__ == '__main__':
    import os

    from screening.prepare import original_inputs, verify_inputs

    os.umask(0o077)
    verify_inputs(original_inputs())
    print(json.dumps(build(ROOT_DATA), indent=2))
