"""Rebuild both reference queues alongside a filtering-only intervention."""

import random
from collections import Counter, defaultdict

import numpy as np

from benchmark_eval.storage import sha
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import learning_data as data
from . import study_learning as first
from .learning_batches import table, unpack
from .study_joint import parent


def generate(pool, clean, seed):
    rng = random.Random(seed + 2)
    seeds = {k: rng.getrandbits(64) for k in sorted(clean)}
    queues = {
        name: {k: data.sampler(records[k], random.Random(s), balance) for k, s in seeds.items()}
        for name, records, balance in [('raw', pool, False), ('filter', clean, False), ('clean', clean, True)]
    }
    # Reproduce RNG consumption for the unchanged fact orders.
    rng.shuffle(list(range(1920)))
    for _ in range(8):
        rng.shuffle(list(range(240)))
    original = {name: table(name, seed) for name in ('raw', 'clean')}
    arrays = {name: data.arrays() for name in queues}
    groups = defaultdict(set)
    distinct = defaultdict(set)
    draws = defaultdict(Counter)
    for i, slots in enumerate(data.draw_slots(pool, clean, seed)):
        for j, k in enumerate(slots):
            task, src, w = k
            draws[task][src] += 1
            if task == 'fact':
                continue
            perm = rng.getrandbits(64)
            for name, streams in queues.items():
                x, y, g, key, _, _ = next(streams[k])
                data.write_row(arrays[name], i, j, w, task, x, y, random.Random(perm))
                if name == 'filter':
                    groups[task].add(g)
                    distinct[task].add(key)
        if slots[0][0] == 'fact':
            for records in arrays.values():
                for field in records:
                    records[field][i] = original['raw'][field][i]
    for name, ref in original.items():
        need(all(np.array_equal(ref[k], arrays[name][k]) for k in ref), 'Could not replay reference batches')
    need(draws == read(first.MANIFEST)['seeds'][str(seed)]['draws'], 'Source drift')
    return arrays['filter'], dict(
        groups=dict(fact=1920, **{k: len(v) for k, v in groups.items()}),
        distinct=dict(fact=1920, **{k: len(v) for k, v in distinct.items()}),
    )


def build(folder):
    folder.mkdir(mode=0o700, exist_ok=False)
    pool, _, answers, counts = data.collect(load_tokenizer(parent()))
    clean = data.curate(pool, answers, counts)
    need(counts == read(first.MANIFEST)['filters'], 'Filter drift')
    result = {}
    for seed in data.SEEDS:
        records, info = generate(pool, clean, seed)
        path = folder / f'filter-{seed}.npz'
        np.savez(path, **records)
        result[str(seed)] = dict(sha256=sha(path), **info)
    return result


def batches(folder, seed):
    with np.load(folder / f'filter-{seed}.npz', allow_pickle=False) as datafile:
        records = dict(datafile)
    for i, task in enumerate(data.schedule(seed)):
        x, y = unpack(records, task, i)
        language = task in ('language', 'fact')
        tokens = int(np.count_nonzero(x[:, 1:] if language else x))
        targets = int(y.sum()) if language else len(y) * (2 if task == 'span' else 1)
        yield task, x, y, tokens, targets, i
