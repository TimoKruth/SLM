"""Predeclared matched exposures, locked scoring and paired uncertainty for the causal 98M decoder."""

import math
from types import SimpleNamespace

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import normalized
from screening.prepare import CHECKPOINT, CHECKPOINT_SHA256, DATA, MODEL, need
from slm.artifacts import load_tokenizer, resolve_model, validate_weights
from tools.screen_report import check_weights, read

from . import clues_data as data
from . import learning_data, retired_matched, study_scratch
from .run import inputs as freeze

RUN = ROOT / 'runs/clues-2027-01-01'
REPORT = ROOT / 'reports/clues-2027-01-01'
ARMS = {
    f'{kind}-{i}': (kind, seed)
    for i, seed in enumerate(data.SEEDS, 1)
    for kind in (data.KINDS if i % 2 else reversed(data.KINDS))
}
RECIPE = dict(
    phases=['clues'],
    seconds=1800,
    arms=list(ARMS),
    seeds=data.SEEDS,
    updates=data.SIZE * data.PASSES // data.BATCH,
    batch=data.BATCH,
    parameters=712704,
    depth=6,
    rank=16,
    base=CHECKPOINT_SHA256,
    peak=3e-4,
    limit=16,
)
PANELS = ('anchor', 'reserved', 'triviaqa', 'sciq')
FILES = ('training', 'requests', 'labels', 'retire', 'lock')


def parent():
    return resolve_model(MODEL, CHECKPOINT.parent.name)


def worker(phase):
    need(phase == 'clues', 'Wrong phase')
    return 'fastcycle.clues_worker'


def fixed(run):
    need(run == RUN and run.resolve() == run, 'Invalid directory')
    return [
        *parent().inputs,
        REPORT / 'PROTOCOL.md',
        DATA / 'records.jsonl',
        DATA / 'confirmation.jsonl',
        *study_scratch.inputs(study_scratch.RUN),
        retired_matched.REQUESTS,
        *(learning_data.ROOT_DATA / p for p in ('clean-30125001.npz', 'answers.json', 'recall.json')),
        *(
            ROOT / 'fastcycle' / (name + '.py')
            for name in (
                'study_scratch',
                'retired_matched',
                'learning_batches',
                'acquisition_data',
                'align_data',
                'align_worker',
                'cache_worker',
                'joint_worker',
                'low_rank',
                'decoding',
                'clues_data',
                'clues_worker',
            )
        ),
    ]


def inputs(run):
    return [*fixed(run), *(run / (name + '.json') for name in FILES)]


def prepare(run):
    f = parent()
    check_weights(f.weights)
    need(sha(f.weights) == CHECKPOINT_SHA256 and validate_weights(f) == 97536768, 'Unexpected parent')
    need(sha(f.tokenizer) == sha(DATA / 'tokenizer.json'), 'Different tokenizer')
    policy = SimpleNamespace(__file__=__file__, inputs=fixed)
    lock = freeze(policy, run)
    tok = load_tokenizer(f)
    files, coverage = data.draw(tok)
    data.pack(tok, files['training'])
    for name, obj in dict(**files, lock=lock).items():
        write(run / (name + '.json'), obj)
    need(lock == freeze(policy, run), 'Changed inputs during draw')
    return coverage


def rate(i):
    frac = max(0, (i - 32) / (RECIPE['updates'] - 32))
    return RECIPE['peak'] * min(1, i / 32) * (0.55 + 0.45 * math.cos(math.pi * frac))


def compare(base, new):
    a, b = np.asarray(base, dtype=float), np.asarray(new, dtype=float)
    need(
        a.shape == b.shape and a.ndim == 2 and a.shape[0] == len(data.SEEDS) and a.shape[1] > 0,
        'Invalid pairing',
    )
    gaps = b - a
    items = gaps.mean(axis=0)
    draws = np.random.default_rng(27010104).choice(items, (10000, len(items))).mean(axis=1)
    return dict(
        questions=len(items),
        net_by_seed=gaps.sum(axis=1).astype(int).tolist(),
        delta_pp=round(100 * float(items.mean()), 3),
        interval_pp=np.round(np.percentile(draws * 100, [2.5, 97.5]), 3).tolist(),
    )


def summarize(journals, labels, counts):
    need(
        set(journals) == {'parent', *ARMS}
        and set(counts) == set(PANELS)
        and len(labels) == sum(counts.values()),
        'Missing endpoint',
    )
    need(
        counts['anchor'] == counts['reserved'] == data.SIZE
        and labels[: data.SIZE] == labels[data.SIZE : 2 * data.SIZE],
        'Invalid key',
    )
    practiced = set(map(data.key, labels[: data.SIZE]))
    scores = {}
    hits = {}
    for name, rows in journals.items():
        need(len(rows) == len(labels), 'Truncated journal')
        scores[name] = {}
        start = 0
        for panel in PANELS:
            end = start + counts[panel]
            batch = rows[start:end]
            need(
                all(
                    type(r['tokens']) is int
                    and 0 <= r['tokens'] <= RECIPE['limit']
                    and isinstance(r['text'], str)
                    for r in batch
                ),
                'Invalid answer',
            )
            stops = [r['tokens'] == RECIPE['limit'] for r in batch]
            correct = [
                int(not stop and normalized(r['text']) == normalized(a))
                for r, a, stop in zip(batch, labels[start:end], stops, strict=True)
            ]
            hits[name, panel] = correct
            scores[name][panel] = dict(
                correct=sum(correct),
                cutoffs=sum(stops),
                practiced=sum(data.key(r['text']) in practiced for r in batch),
            )
            start = end

    def series(kind, panel):
        return [hits[f'{kind}-{i}', panel] for i in range(1, 4)]

    contrasts = {
        b + '-' + a: compare(series(a, 'reserved'), series(b, 'reserved'))
        for a, b in (('repeat', 'balance'), ('repeat', 'vary'), ('vary', 'curate'), ('curate', 'balance'))
    }
    main = contrasts['balance-repeat']

    def total(kind, panel, field='correct'):
        return sum(scores[f'{kind}-{i}'][panel][field] for i in range(1, 4))

    gates = dict(
        interval=main['interval_pp'][0] > 0,
        consistent=min(main['net_by_seed']) > 0,
        anchor=total('balance', 'anchor') >= total('repeat', 'anchor') - 6,
        stops=sum(total('balance', p, 'cutoffs') - total('repeat', p, 'cutoffs') for p in PANELS) <= 6,
        **{p: total('balance', p) >= 3 * scores['parent'][p]['correct'] - 6 for p in PANELS[2:]},
    )
    return dict(scores=scores, contrasts=contrasts, gates=gates, advance=all(gates.values()))


def score(run, plan, digest):
    lock = read(run / 'locked.json')
    need(lock['plan'] == digest and set(lock['journals']) == {'parent', *ARMS}, 'Not sealed')
    journals = {}
    for name, h in lock['journals'].items():
        path = run / name / 'answers.json'
        need(sha(path) == h, 'Changed journal')
        journals[name] = read(path)
    for name in FILES:
        path = run / (name + '.json')
        need(sha(path) == plan['inputs'][str(path)], 'Changed cohort')
    return summarize(journals, read(run / 'labels.json'), plan['coverage']['counts'])
