"""Freeze reader batches, training policy and endpoint validation."""

import json
import math

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from screening.prepare import CHECKPOINT_SHA256, DATA, need
from slm.artifacts import load_tokenizer, validate_weights
from tools.screen_report import check_weights, read

from .span_data import POSITIONS, WIDTHS, build
from .study_transfer import parent

RECIPE = dict(
    seconds=8100,
    phases=['reader'],
    arms={'upper': 4, 'full': 12},
    seed=30122026,
    lr=3e-5,
    warmup=300,
    updates=9000,
    parent=CHECKPOINT_SHA256,
)
PROTOCOL = ROOT / 'reports/overnight-2026-12-30/READER.md'


def worker(phase):
    return 'fastcycle.reader_worker'


def inputs(run):
    return [
        ROOT / 'fastcycle' / name
        for name in ('campaign.py', 'span_model.py', 'span_data.py', 'reader_worker.py', 'study_transfer.py')
    ] + [PROTOCOL, *parent().inputs, DATA / 'records.jsonl', DATA / 'confirmation.jsonl', run / 'batches.npz']


def prepare(run):
    need(sha(parent().weights) == RECIPE['parent'] and validate_weights(parent()) == 97536768, 'Parent drift')
    return build(run, load_tokenizer(parent()), RECIPE)


def rate(step):
    fraction = max(0, (step - RECIPE['warmup']) / (RECIPE['updates'] - RECIPE['warmup']))
    return RECIPE['lr'] * min(1.0, step / RECIPE['warmup']) * (0.55 + 0.45 * math.cos(math.pi * fraction))


def report(run, plan, timings):
    steps = RECIPE['updates']
    need(timings['reader']['observed_training_steps'] == steps * len(RECIPE['arms']), 'Wrong step count')
    with np.load(run / 'batches.npz', allow_pickle=False) as data:
        widths = data['widths']
        need(set(widths).issubset(WIDTHS) and len(widths) == steps, 'Invalid widths')
        tokens = np.count_nonzero(data['ids'], axis=1).cumsum()
        examples = (POSITIONS // widths).cumsum()
    coverage = plan['coverage']
    need(tokens[-1] == coverage['positions'] and examples[-1] == coverage['examples'], 'Coverage mismatch')
    arms = {}
    for arm, depth in RECIPE['arms'].items():
        folder = run / arm
        final = read(folder / 'trained.json')
        weights = folder / 'reader.safetensors'
        path = folder / 'steps.jsonl'
        need(
            final['journal'] == sha(path) and final['weights'] == sha(weights) and final['depth'] == depth,
            'Endpoint drift',
        )
        check_weights(weights)
        with weights.open('rb') as stream:
            meta = json.loads(stream.read(int.from_bytes(stream.read(8), 'little')))
        need(
            meta['head.weight']['shape'] == [2, 768]
            and sum(math.prod(v['shape']) for k, v in meta.items() if k != '__metadata__') == 97536768 + 1536,
            'Invalid reader dimensions',
        )
        history = [json.loads(line) for line in path.read_bytes().splitlines()]
        need(len(history) == steps and final['last'] == history[-1], 'Incomplete training')
        elapsed = 0
        for i, row in enumerate(history, 1):
            need(
                row['step'] == i
                and row['lr'] == rate(i)
                and row['tokens'] == tokens[i - 1]
                and row['targets'] == examples[i - 1] * 2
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
