"""Read-only views over aligned queues, with fully replayable ordering."""

import math
from collections import Counter

import numpy as np

from screening.prepare import need

from .learning_data import ROOT_DATA, SEEDS, UPDATES, schedule


def table(name, seed):
    key = 'clean' if name == 'ordered' else name
    with np.load(ROOT_DATA / f'{key}-{seed}.npz', allow_pickle=False) as data:
        return {k: data[k] for k in ('ids', 'labels', 'widths')}


def unpack(data, task, i):
    w = int(data['widths'][i])
    need(w in (128, 192, 256, 512, 1024), 'Bad batch width')
    n = max(1, 768 // w)
    x = data['ids'][i, : n * w].reshape(n, w)
    y = data['labels'][i, :n, : {'language': 192, 'fact': 192, 'option': 9, 'span': 17}[task]]
    return x, y


def order(tasks, losses, window=400):
    indices = list(range(len(tasks)))
    expected = [i for i, t in enumerate(tasks) if t == 'option']
    need(len(losses) == len(expected) and all(0 <= v < math.inf for v in losses), 'Bad difficulty labels')
    by_id = dict(zip(expected, losses, strict=True))
    for start in range(0, len(tasks), window):
        slots = [i for i in range(start, min(len(tasks), start + window)) if i in by_id]
        for dst, src in zip(slots, sorted(slots, key=by_id.get), strict=True):
            indices[dst] = src
    return indices


def batches(name, losses=None):
    seed = SEEDS[int(name[-1]) - 1]
    data = table(name[:-1], seed)
    tasks = schedule(seed)
    indices = order(tasks, losses) if name.startswith('ordered') else range(UPDATES)
    for task, i in zip(tasks, indices, strict=True):
        x, y = unpack(data, task, i)
        language = task in ('language', 'fact')
        tokens = int(np.count_nonzero(x[:, 1:] if language else x))
        targets = int(y.sum()) if language else len(y) * (2 if task == 'span' else 1)
        yield task, x, y, tokens, targets, i


def validate(seed):
    tables = [table(k, seed) for k in ('raw', 'clean', 'repeat')]
    raw, clean, repeat = tables
    tasks = schedule(seed)
    facts = [Counter() for _ in tables]
    for i, task in enumerate(tasks):
        need(len({int(t['widths'][i]) for t in tables}) == 1, 'Mismatched width')
        for field in clean:
            other = raw if task == 'fact' else repeat
            need(np.array_equal(clean[field][i], other[field][i]), 'Non-intervention data drift')
        for j, t in enumerate(tables):
            x, y = unpack(t, task, i)
            need(np.all(np.any(x, axis=1)) and x.size <= 1024, 'Invalid inputs')
            if task == 'option':
                ends = y[:, 1:]
                need(
                    np.all(y[:, 0] >= 0)
                    and np.all(y[:, 0] < 8)
                    and np.all((ends >= 0).sum(axis=1) >= 2)
                    and np.all(ends < x.shape[1])
                    and np.all(ends[np.arange(len(y)), y[:, 0]] >= 0),
                    'Invalid options',
                )
            elif task == 'span':
                need(
                    np.all(y[:, 1] >= y[:, 0]) and np.all(y[:, 2] >= y[:, 1]) and np.all(y < x.shape[1]),
                    'Bad spans',
                )
            else:
                need(
                    x.shape == y.shape and np.all((y == 0) | (y == 1)) and np.all(y.sum(1) > 0),
                    'Invalid targets',
                )
                if task == 'fact':
                    facts[j].update(row.tobytes() for row in x)
    need(
        facts[0] == facts[1]
        and len(facts[1]) == 1920
        and set(facts[1].values()) == {1}
        and facts[2].keys() <= facts[1].keys()
        and len(facts[2]) == 240
        and set(facts[2].values()) == {8},
        'Bad fact overlap',
    )
    return Counter(tasks)
