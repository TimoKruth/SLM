"""Freeze matched training arms, with one extra ranking term in the second arm."""

import json
import math

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from screening.prepare import CHECKPOINT_SHA256, DEV, UPDATES, need
from slm.artifacts import resolve_model, validate_weights
from tools.screen_report import check_weights, read

from .grounding_data import BATCH, SEED, WIDTH, build
from .study_transfer import parent

ARMS = {'supervised': 0.0, 'contrastive': 0.25}
PROTOCOL = ROOT / 'reports/grounding-2026-12-29/PROTOCOL.md'
RECIPE = dict(
    seconds=1200,
    phases=['grounding'],
    updates_per_arm=UPDATES,
    weights=ARMS,
    seed=SEED,
    lr=1e-5,
    warmup=100,
    parent=CHECKPOINT_SHA256,
    width=WIDTH,
    batch=BATCH,
)


def worker(phase):
    return 'fastcycle.grounding_worker'


def inputs(run):
    return [
        ROOT / 'fastcycle' / name
        for name in (
            'campaign.py',
            'grounding_worker.py',
            'grounding_data.py',
            'study_transfer.py',
            'align_worker.py',
            'alignment.py',
            'align_data.py',
            'transfer_worker.py',
        )
    ] + [
        ROOT / 'wording/design.py',
        PROTOCOL,
        DEV,
        run / 'batches.npy',
        run / 'pairs.json',
        run / 'keys.json',
        *parent().inputs,
    ]


def prepare(run):
    need(
        sha(parent().weights) == CHECKPOINT_SHA256 and validate_weights(parent()) == 97536768, 'Parent drift'
    )
    return build(run)


def rate(step):
    return RECIPE['lr'] * min(step / RECIPE['warmup'], 1.0)


def report(run, plan, timings):
    need(timings['grounding']['observed_training_steps'] == len(ARMS) * UPDATES, 'Wrong update count')
    ids, mask = np.load(run / 'batches.npy', allow_pickle=False)
    tokens = np.count_nonzero(ids[:, :, 1:], axis=(1, 2)).cumsum()
    targets = mask.sum(axis=(1, 2)).cumsum()
    need(
        int(tokens[-1]) == plan['coverage']['nonpadding_positions']
        and int(targets[-1]) == plan['coverage']['scored_positions'],
        'Coverage mismatch',
    )
    arms = {}
    for arm, coefficient in ARMS.items():
        folder = run / arm
        final = read(folder / 'trained.json')
        f = resolve_model(folder, 'checkpoint-0001000')
        log = folder / 'steps.jsonl'
        need(
            validate_weights(f) == 97536768
            and sha(f.weights) == final['weights']
            and sha(f.tokenizer) == sha(parent().tokenizer)
            and sha(log) == final['journal'],
            'Training drift',
        )
        check_weights(f.weights)
        history = [json.loads(line) for line in log.read_bytes().splitlines()]
        need(len(history) == UPDATES and history[-1] == final['last'], 'Training incomplete')
        elapsed = 0
        for i, r in enumerate(history, 1):
            need(
                r['step'] == i
                and r['coefficient'] == coefficient
                and r['lr'] == rate(i)
                and r['tokens'] == tokens[i - 1]
                and r['targets'] == targets[i - 1]
                and r['elapsed'] > elapsed
                and all(math.isfinite(r[k]) for k in ('elapsed', 'norm', 'loss')),
                'Bad update',
            )
            elapsed = r['elapsed']
        arms[arm] = dict(**final, positions_per_second=round(tokens[-1] / elapsed, 2))
    need(len({v['weights'] for v in arms.values()} | {CHECKPOINT_SHA256}) == 3, 'Repeated weights')
    return dict(coverage=plan['coverage'], arms=arms)
