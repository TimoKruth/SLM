"""Audit matched order-augmentation treatments using private Fresh47 training records."""

import json
import math

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from screening.prepare import CHECKPOINT_SHA256, DATA, need
from slm.artifacts import load_tokenizer, validate_weights
from tools.screen_report import check_weights, read

from .option_data import build
from .span_data import POSITIONS, WIDTHS
from .study_transfer import parent

RECIPE = dict(
    seconds=12600,
    phases=['options'],
    arms=['ordered', 'shuffled'],
    depth=4,
    lr=2e-5,
    warmup=400,
    updates=12000,
    snapshot=1000,
    reservoir=16000,
    seed=30122027,
    parent=CHECKPOINT_SHA256,
)


def worker(phase):
    return 'fastcycle.option_worker'


def inputs(run):
    result = [
        ROOT / 'fastcycle' / (name + '.py')
        for name in (
            'adapter',
            'calculation',
            'decoding',
            'select_worker',
            'selection',
            'alignment',
            'align_data',
            'campaign',
            'study_transfer',
            'options',
            'option_model',
            'option_worker',
            'supervised',
            'recovery',
            'option_data',
            'span_model',
            'span_data',
        )
    ]
    return result + [
        ROOT / 'wording/design.py',
        ROOT / 'reports/overnight-2026-12-30/OPTIONS.md',
        DATA / 'records.jsonl',
        DATA / 'confirmation.jsonl',
        run / 'batches.npz',
        *parent().inputs,
    ]


def prepare(run):
    need(sha(parent().weights) == RECIPE['parent'] and validate_weights(parent()) == 97536768, 'Parent drift')
    return build(run, load_tokenizer(parent()), RECIPE)


def rate(step):
    fraction = max(0, (step - RECIPE['warmup']) / (RECIPE['updates'] - RECIPE['warmup']))
    return RECIPE['lr'] * min(1.0, step / RECIPE['warmup']) * (0.55 + 0.45 * math.cos(math.pi * fraction))


def validate_batches(ids, labels, widths):
    need(set(widths).issubset(WIDTHS) and ids.shape == (2, len(widths), POSITIONS), 'Invalid batches')
    need(np.array_equal(labels[0, :, :, 0], labels[1, :, :, 0]), 'Targets changed')
    need(np.array_equal(ids[0] != 0, ids[1] != 0), 'Padding changed')
    for w in set(widths):
        group = widths == w
        n = POSITIONS // int(w)
        seq = ids[:, group].reshape(2, -1, int(w))
        lab = labels[:, group, :n].reshape(2, -1, labels.shape[-1])
        lengths = np.count_nonzero(seq, axis=2)
        ends = lab[:, :, 1:]
        counts = (ends >= 0).sum(axis=2)
        need(
            np.array_equal(counts[0], counts[1])
            and (counts >= 2).all()
            and (lab[:, :, 0] >= 0).all()
            and (lab[:, :, 0] < counts).all()
            and (ends < lengths[:, :, None]).all()
            and (ends.max(axis=2) == lengths - 1).all(),
            'Invalid option coordinates',
        )
        need((np.take_along_axis(seq, np.maximum(ends, 0), axis=2)[ends >= 0] == 2).all(), 'Invalid markers')
        need(np.array_equal(np.sort(seq[0], axis=1), np.sort(seq[1], axis=1)), 'Different token sets')
    return np.count_nonzero(ids[0], axis=1).cumsum(), (POSITIONS // widths).cumsum()


def report(run, plan, timings):
    steps = RECIPE['updates']
    need(timings['options']['observed_training_steps'] == steps * len(RECIPE['arms']), 'Wrong step count')
    with np.load(run / 'batches.npz', allow_pickle=False) as data:
        tokens, examples = validate_batches(data['ids'], data['labels'], data['widths'])
    coverage = plan['coverage']
    need(
        len(tokens) == steps and tokens[-1] == coverage['positions'] and examples[-1] == coverage['examples'],
        'Coverage mismatch',
    )
    arms = {}
    for arm in RECIPE['arms']:
        folder = run / arm
        final = read(folder / 'trained.json')
        weights = folder / 'ranker.safetensors'
        path = folder / 'steps.jsonl'
        need(final['journal'] == sha(path) and final['weights'] == sha(weights), 'Endpoint drift')
        check_weights(weights)
        with weights.open('rb') as stream:
            meta = json.loads(stream.read(int.from_bytes(stream.read(8), 'little')))
        need(
            meta['head.weight']['shape'] == [1, 768]
            and sum(math.prod(v['shape']) for k, v in meta.items() if k != '__metadata__') == 97536768 + 768,
            'Invalid ranker dimensions',
        )
        history = [json.loads(line) for line in path.read_bytes().splitlines()]
        need(len(history) == steps and final['last'] == history[-1], 'Incomplete training')
        elapsed = 0
        for i, row in enumerate(history, 1):
            need(
                row['step'] == i
                and row['lr'] == rate(i)
                and row['tokens'] == tokens[i - 1]
                and row['targets'] == examples[i - 1]
                and row['elapsed'] > elapsed
                and all(math.isfinite(row[k]) for k in ('loss', 'elapsed', 'norm')),
                'Bad update',
            )
            elapsed = row['elapsed']
        arms[arm] = dict(
            **final,
            positions_per_second=round(int(tokens[-1]) / elapsed, 2),
            loss_by_1000=[
                round(sum(r['loss'] for r in history[i : i + 1000]) / 1000, 4) for i in range(0, steps, 1000)
            ],
        )
    need(len({r['weights'] for r in arms.values()}) == len(arms), 'Duplicate endpoints')
    return dict(coverage=coverage, arms=arms)
