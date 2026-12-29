"""One fixed update budget on independent, equally weighted training examples."""

import json
import math
from collections import Counter

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from screening.prepare import CHECKPOINT, CHECKPOINT_SHA256, DATA, MODEL, UPDATES, Sampler, need
from slm.artifacts import resolve_model, validate_weights
from slm.breadth import BENCHMARK47_FAMILIES, sampling_weights
from tools.screen_report import check_weights, read

RECIPE = dict(
    seconds=1200,
    phases=['transfer'],
    updates=UPDATES,
    batch=8,
    length=256,
    lr=1e-5,
    warmup=100,
    seed=20261230,
    parent=CHECKPOINT_SHA256,
)


def worker(phase):
    return 'fastcycle.transfer_worker'


def parent():
    return resolve_model(MODEL, CHECKPOINT.parent.name)


def inputs(run):
    return [
        ROOT / 'fastcycle' / name
        for name in ('transfer_worker.py', 'campaign.py', 'align_worker.py', 'alignment.py', 'align_data.py')
    ] + [
        ROOT / 'wording/design.py',
        ROOT / 'reports/transfer-2026-12-29/TRAINING.md',
        run / 'train.npy',
        *parent().inputs,
    ]


def prepare(run):
    need(
        sha(parent().weights) == CHECKPOINT_SHA256 and validate_weights(parent()) == 97536768, 'Parent drift'
    )
    s = Sampler(DATA, 'train', RECIPE['seed'], context=RECIPE['length'])
    expected = sampling_weights(s.names, families=BENCHMARK47_FAMILIES)
    need(
        set(s.names) == set(expected) and np.allclose(s.probs, [expected[n] for n in s.names]),
        'Sampling drift',
    )
    count = UPDATES * RECIPE['batch']
    data = np.zeros((2, count, RECIPE['length']), dtype=np.uint16)
    counts = Counter()
    unique = set()
    for i, src in enumerate(s.rng.choice(s.names, count, p=s.probs).tolist()):
        off, n = map(int, s.indices[src][s.rng.integers(len(s.indices[src]))])
        ids = s.tokens[src][off : off + n]
        start = int(np.argmax(s.answers[src][off : off + n])) + 1
        need(ids[0] == 1 and ids[start - 2] == 4 and start < n - 2 and ids[-2] == 2, 'Malformed example')
        data[0, i, :n] = ids
        data[1, i, start : n - 1] = 1
        counts[src] += 1
        unique.add((src, off))
    need(len(counts) == 47, 'Missing sources')
    np.save(run / 'train.npy', data, allow_pickle=False)
    return dict(
        records=count,
        unique=len(unique),
        sources=counts,
        targets=int(data[1].sum()),
        tokens=int(np.count_nonzero(data[0, :, 1:])),
    )


def report(run, plan, timings):
    folder = run / 'candidate'
    meta = read(folder / 'trained.json')
    f = resolve_model(folder, 'checkpoint-0001000')
    log = folder / 'steps.jsonl'
    need(
        sha(f.weights) == meta['weights']
        and sha(f.tokenizer) == sha(parent().tokenizer)
        and validate_weights(f) == 97536768
        and sha(log) == meta['journal'],
        'Endpoint drift',
    )
    check_weights(f.weights)
    rows = [json.loads(line) for line in log.read_bytes().splitlines()]
    need(len(rows) == timings['transfer']['observed_training_steps'] == UPDATES, 'Step count')
    for i, r in enumerate(rows, 1):
        need(
            r['step'] == i
            and r['lr'] == RECIPE['lr'] * min(1, i / RECIPE['warmup'])
            and all(math.isfinite(r[k]) for k in ('loss', 'norm', 'elapsed')),
            'Bad update',
        )
    need(rows[-1]['elapsed'] > 0 and meta['last'] == rows[-1], 'Incorrect endpoint')
    return dict(
        training=plan['coverage'],
        endpoint=meta,
        tokens_per_second=round(plan['coverage']['tokens'] / rows[-1]['elapsed'], 2),
    )
