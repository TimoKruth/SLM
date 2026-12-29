"""Freeze paired natural-order and shuffled batches on available training families."""

import json
import random
from collections import Counter, defaultdict

import numpy as np

from prompt_study.policy import CHOICE_SOURCES
from screening.prepare import DATA, LABELS, fingerprint, need
from slm.breadth import BENCHMARK47_FAMILIES, sampling_weights

from .options import LIMIT, encode_options, parse_options
from .span_data import POSITIONS, WIDTHS

SOURCES = sorted(CHOICE_SOURCES | LABELS | {'winogrande'})


def records(seed, cap):
    # A bounded, reproducible reservoir per source. Recheck all selected groups after
    # the complete scan, so record ordering cannot hide later development records.
    held = set()
    pairs = set()
    counts = Counter()
    pools = defaultdict(list)
    rng = random.Random(seed)
    for name in ('confirmation.jsonl', 'records.jsonl'):
        with (DATA / name).open() as stream:
            for line in stream:
                row = json.loads(line)
                source = row['source']
                if row['split'] != 'train':
                    held.add(row['group'])
                    pairs.add(fingerprint(row['prompt'], row['answer']))
                elif source in SOURCES:
                    need(name == 'records.jsonl' and row['original_split'] == 'train', 'Invalid provenance')
                    counts[source] += 1
                    index = rng.randrange(counts[source]) if counts[source] > cap else counts[source] - 1
                    if index < cap:
                        if index == len(pools[source]):
                            pools[source].append(row)
                        else:
                            pools[source][index] = row
    for source in SOURCES:
        for row in pools.pop(source):
            need(
                row['group'] not in held and fingerprint(row['prompt'], row['answer']) not in pairs,
                'Held-out training example',
            )
            yield source, row


def build(run, tok, recipe):
    pools = defaultdict(list)
    counts = Counter()
    for source, row in records(recipe['seed'], recipe['reservoir']):
        parsed = parse_options(row['prompt'])
        if parsed is None or (target := parsed.target(row['answer'])) is None:
            continue
        encoded = encode_options(tok, parsed)
        if not encoded:
            continue
        width = next(w for w in WIDTHS if len(encoded) <= w)
        pools[source, width].append((encoded, target, row['group']))
        counts[source] += 1
    need(sorted(counts) == SOURCES, 'Missing option training source')
    mass = sampling_weights(SOURCES, families=BENCHMARK47_FAMILIES)
    weights = {k: mass[k[0]] * len(v) / counts[k[0]] for k, v in pools.items()}
    draws, indices = Counter(), Counter()
    groups = set()
    rng = random.Random(recipe['seed'])
    permutations = random.Random(recipe['seed'] + 1)
    steps = recipe['updates']
    ids = np.zeros((2, steps, POSITIONS), dtype=np.uint16)
    labels = np.full((2, steps, POSITIONS // min(WIDTHS), 1 + LIMIT), -1, dtype=np.int32)
    widths = np.empty(steps, dtype=np.int32)
    changed = 0
    for i, (_, w) in enumerate(rng.choices(list(weights), weights=list(weights.values()), k=steps)):
        widths[i] = w
        keys = [key for key in weights if key[1] == w]
        for j, key in enumerate(rng.choices(keys, weights=[weights[k] for k in keys], k=POSITIONS // w)):
            pool = pools[key]
            index = indices[key] % len(pool)
            if not index:
                rng.shuffle(pool)
            ex, target, group = pool[index]
            indices[key] += 1
            draws[key[0]] += 1
            groups.add(group)
            order = list(range(len(ex.options)))
            shuffled = order.copy()
            permutations.shuffle(shuffled)
            changed += int(order != shuffled)
            for k, perm in enumerate((order, shuffled)):
                seq, ends = ex.ordered(perm)
                ids[k, i, j * w : j * w + len(seq)] = seq
                labels[k, i, j] = [target, *ends]
    np.savez(run / 'batches.npz', ids=ids, labels=labels, widths=widths)
    return dict(
        eligible=counts,
        draws=draws,
        groups=len(groups),
        steps_by_width=Counter(map(str, widths)),
        positions=int(np.count_nonzero(ids[0])),
        examples=sum(draws.values()),
        reordered=changed,
    )
