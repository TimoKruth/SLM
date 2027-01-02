"""Write blind intermediate journals and verify first crossings against the sealed ledger."""

import json
import time

import numpy as np

from benchmark_eval.storage import sha
from screening.prepare import need
from tools.screen_report import read

from .choice_order import rank
from .study_tandem import TRACKS, predictions


def record(track, seconds, tok, prompts, guard):
    guard()
    track.model.eval()
    try:
        scores = rank(track.model, tok, prompts, 'dual', guard, lambda *_: None)[:, :2]
        predictions(scores, prompts)
    finally:
        track.model.train()
    path = track.folder / f'blind-{seconds}.npy'
    with path.open('xb') as f:
        np.save(f, scores, allow_pickle=False)
    receipt = dict(
        plan=track.state['signature'],
        step=track.state['step'],
        seconds=track.state['seconds'],
        at=time.time(),
        sha256=sha(path),
    )
    with path.with_suffix('.json').open('x') as out:
        json.dump(receipt, out, allow_nan=False)


def first_crossings(rows, limits):
    found = {}
    for row in rows:
        for t in limits:
            if row['seconds'] >= t:
                found.setdefault((row['track'], t), row)
    need(set(found) == {(k, t) for k in TRACKS for t in limits}, 'Missing training horizon')
    return found


def verify(run, digest, limits, prompts):
    lock = read(run / 'locked.json')
    ledger = run / 'steps.jsonl'
    need(lock['plan'] == digest and lock['ledger'] == sha(ledger), 'Bad training seal')
    rows = (json.loads(r) for r in ledger.read_bytes().splitlines())
    first = first_crossings(rows, limits)
    decisions = {}
    for name in TRACKS:
        previous = read(run / 'authorization.json')['start']
        for t in limits:
            path = run / name / f'blind-{t}.npy'
            receipt = read(path.with_suffix('.json'))
            row = first[name, t]
            need(
                receipt['plan'] == digest
                and previous < receipt['at'] <= lock['at']
                and receipt['step'] == row['step']
                and receipt['seconds'] == row['seconds']
                and receipt['sha256'] == sha(path),
                'Changed intermediate journal',
            )
            previous = receipt['at']
            decisions[name, t] = predictions(np.load(path, allow_pickle=False), prompts)
    return decisions
