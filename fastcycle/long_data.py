"""One filtered Fresh47 training reservoir, paired shuffled schedules and real exposure counts."""

import json
import random
from collections import Counter, defaultdict

import numpy as np

from benchmark_eval.tasks import normalized
from screening.prepare import DATA, encode, need
from slm.breadth import BENCHMARK47_FAMILIES, sampling_weights

from . import option_data, span_data
from .adapter_panel import SPLITS
from .align_data import loss_mask
from .options import encode_options, parse_options
from .replication_panel import body_key
from .study_fallback import SOURCES, short

BLOCK = ['option'] * 14 + ['span'] * 3 + ['language'] * 3
WIDTHS = (128, 256, 512, 1024)
ROUTES = {'option': option_data.SOURCES, 'span': span_data.SOURCES, 'language': SOURCES}


def reservoir():
    held = set()
    prompts = set()
    bodies = set()
    seen = Counter()
    scanned = Counter()
    pools = defaultdict(list)
    rng = random.Random(30124000)
    sources = set().union(*ROUTES.values())
    for name in ('confirmation.jsonl', 'records.jsonl'):
        with (DATA / name).open() as stream:
            for line in stream:
                row = json.loads(line)
                src = row['source']
                scanned[row['split']] += 1
                if row['split'] != 'train':
                    held.add(row['group'])
                    prompts.add(normalized(row['prompt']))
                    if b := body_key(row['prompt']):
                        bodies.add(b)
                elif src in sources:
                    need(name == 'records.jsonl' and row['original_split'] == 'train', 'Invalid provenance')
                    seen[src] += 1
                    limit = 3500
                    index = rng.randrange(seen[src]) if seen[src] > limit else seen[src] - 1
                    if index == len(pools[src]):
                        pools[src].append(row)
                    elif index < limit:
                        pools[src][index] = row
    need(scanned == SPLITS and set(pools) == sources, 'Invalid training inventory')
    for src in sorted(pools):
        for row in pools.pop(src):
            p = row['prompt']
            if row['group'] in held or normalized(p) in prompts or body_key(p) in bodies:
                continue
            yield src, p, row['answer'], row['group']


def pools(tok):
    result = {k: defaultdict(list) for k in ROUTES}
    for src, p, a, g in reservoir():
        key = normalized(p)
        if src in ROUTES['option']:
            item = parse_options(p)
            if item and (y := item.target(a)) is not None and (ex := encode_options(tok, item)):
                width = next(w for w in WIDTHS if len(ex) <= w)
                result['option'][src, width].append((ex, y, g, key))
        if src in ROUTES['span']:
            passage = span_data.passage(tok, p)
            if passage and a.strip() == a and a and '\n' not in a and (matches := passage.labels(a)):
                width = next(w for w in WIDTHS if len(passage.ids) <= w)
                labels = [passage.first] + [v for pair in matches for v in pair]
                result['span'][src, width].append((passage.ids, labels, g, key))
        if src in ROUTES['language'] and (text := short(dict(source=src, answer=a))):
            ids = encode(tok, p, text)
            if len(ids) <= 192:
                result['language'][src, 192].append((ids, loss_mask(ids, tok), g, key))
    return result


def stream(pool, task, rng):
    counts = Counter()
    for (src, w), items in pool.items():
        counts[src] += len(items)
    need(set(counts) == set(ROUTES[task]), 'Missing source for ' + task)
    mass = sampling_weights(list(counts), families=BENCHMARK47_FAMILIES)
    weights = {k: mass[k[0]] * len(v) / counts[k[0]] for k, v in pool.items()}
    active = defaultdict(list)
    while True:
        _, w = rng.choices(list(weights), weights=list(weights.values()))[0]
        keys = [k for k in pool if k[1] == w]
        size = max(1, 768 // w)
        items = []
        for key in rng.choices(keys, weights=[weights[k] for k in keys], k=size):
            if not active[key]:
                active[key] = pool[key].copy()
                rng.shuffle(active[key])
            items.append((key[0], *active[key].pop()))
        yield w, items


def schedule(seed, updates):
    need(updates > 0 and updates % len(BLOCK) == 0, 'Incomplete blocks')
    rng = random.Random(seed)
    return [task for _ in range(updates // len(BLOCK)) for task in rng.sample(BLOCK, len(BLOCK))]


def build(run, pool, seed, updates):
    rng = random.Random(seed + 100)
    streams = {task: stream(pool[task], task, rng) for task in ROUTES}
    ids = np.zeros((updates, 1024), dtype=np.uint16)
    labels = np.full((updates, 6, 192), -1, dtype=np.int32)
    widths = np.empty(updates, dtype=np.int32)
    sources = {task: Counter() for task in ROUTES}
    questions = defaultdict(set)
    groups = defaultdict(set)
    for i, task in enumerate(schedule(seed, updates)):
        w, items = next(streams[task])
        widths[i] = w
        for j, (src, x, y, g, key) in enumerate(items):
            sources[task][src] += 1
            questions[task].add(key)
            groups[task].add(g)
            if task == 'option':
                order = list(range(len(x.options)))
                rng.shuffle(order)
                x, ends = x.ordered(order)
                y = [y, *ends]
            if task == 'language':
                labels[i, j] = 0
            ids[i, j * w : j * w + len(x)] = x
            labels[i, j, : len(y)] = y
    np.savez(run / f'{seed}.npz', ids=ids, labels=labels, widths=widths)
    return {
        task: dict(
            draws=sum(counts.values()),
            sources=counts,
            groups=len(groups[task]),
            unique_prompts=len(questions[task]),
        )
        for task, counts in sources.items()
    }


def batches(run, seed, updates):
    with np.load(run / f'{seed}.npz', allow_pickle=False) as data:
        ids, labels, widths = data['ids'], data['labels'], data['widths']
    for task, x, y, w in zip(schedule(seed, updates), ids, labels, widths, strict=True):
        n = max(1, 768 // w)
        x = x[: n * w].reshape(n, w)
        y = y[:n, : {'language': 192, 'option': 9, 'span': 17}[task]]
        tokens = int(np.count_nonzero(x[:, 1:] if task == 'language' else x))
        targets = int(y.sum()) if task == 'language' else int(n) * (2 if task == 'span' else 1)
        yield task, x, y, tokens, targets
