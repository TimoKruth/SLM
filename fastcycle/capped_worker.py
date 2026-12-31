"""Monitored CPU training with verified per-source counts and separate prediction export."""

import argparse
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

from benchmark_eval.storage import sha, write
from screening.prepare import need
from screening.worker import progress, tick
from tools.screen_report import read

from . import lexical
from . import study_capped as study
from .lexical_worker import safe
from .options import parse_options
from .power_budget import sample


class Guard:
    def __init__(self, run):
        self.run = run
        self.auth = read(run / 'authorization.json')
        self.next = 0
        self.levels = []

    def __call__(self, force=False):
        tick(self.run, self.auth)
        if force or time.monotonic() >= self.next:
            row = sample(time.time())
            with (self.run / 'battery.jsonl').open('a') as out:
                out.write(json.dumps(dict(**row, at=time.time())) + '\n')
            need(safe(row, not self.levels), 'Battery guard')
            self.levels.append(row['percent'])
            self.next = time.monotonic() + 10


def fit(run, monitor, guard):
    coverage = read(run / 'plan.json')['coverage']
    recipe = study.RECIPE
    n = coverage['training']
    features = []
    counts = Counter()
    start = time.monotonic()
    with monitor.span('lexical.features'), (run / 'train.jsonl').open() as stream:
        for i, line in enumerate(stream):
            if i % 1024 == 0:
                guard()
                progress(run, 'lexical', stage='features', completed=i, total=n)
            r = json.loads(line)
            counts[r['source']] += 1
            features.append((list(lexical.features(parse_options(r['prompt']))), r['target']))
    need(
        len(features) == n and counts == coverage['by_source'] and max(counts.values()) <= recipe['cap'],
        'Training mix drift',
    )
    build = time.monotonic() - start
    weights = np.zeros(recipe['width'])
    accumulator = np.full_like(weights, recipe['initial'])
    indices = list(range(n))
    rng = random.Random(recipe['seed'])
    step = 0
    losses = []
    train = time.monotonic()
    for epoch in range(recipe['epochs']):
        rng.shuffle(indices)
        loss_sum = 0
        for offset in range(0, n, recipe['batch']):
            guard()
            group = [features[i] for i in indices[offset : offset + recipe['batch']]]
            with monitor.span('slm.train.main.step'):
                loss = lexical.update(weights, accumulator, group, recipe['rate'])
            step += 1
            loss_sum += len(group) * loss
            if step % 100 == 0 or offset + len(group) == n:
                progress(
                    run, 'lexical', stage='fit', step=step, epoch=epoch + 1, elapsed=time.monotonic() - train
                )
        losses.append(loss_sum / n)
    elapsed = time.monotonic() - train
    need(np.isfinite(weights).all(), 'Invalid weights')
    with (run / 'weights.npy').open('xb') as out:
        np.save(out, weights, allow_pickle=False)
    restored = np.load(run / 'weights.npy', allow_pickle=False)
    need(np.array_equal(restored, weights), 'Reload mismatch')
    return restored, dict(
        rows=n,
        steps=step,
        training_loss=losses,
        feature_seconds=build,
        train_seconds=elapsed,
        weight_bytes=restored.nbytes,
        nonzero=int(np.count_nonzero(restored)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['lexical'], required=True)
    run = parser.parse_args().run
    monitor = globals()['_slm_perf']
    guard = Guard(run)
    need(
        run == study.RUN
        and monitor.mode == 'light'
        and guard.auth['deadline'] <= study.RECIPE['cutoff']
        and guard.auth['budget_seconds'] == study.RECIPE['seconds'],
        'Invalid launch',
    )
    need(
        all(
            os.environ.get(k) == '1'
            for k in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS')
        ),
        'Single-thread math required',
    )
    guard()
    weights, info = fit(run, monitor, guard)
    scores = np.load(study.first.SCORES, allow_pickle=False)
    answers = []
    start = time.monotonic()
    with monitor.span('lexical.score'):
        for i, (prompt, s) in enumerate(zip(read(run / 'requests.json'), scores, strict=True)):
            if i % 64 == 0:
                guard()
                progress(run, 'lexical', stage='choices', completed=i, total=len(scores))
            values = lexical.predict(weights, parse_options(prompt))
            choices = lexical.decisions(s[:2, : len(values)], values)
            answers.append(dict(index=i, logits=values.tolist(), choices=choices))
    info['choice_seconds'] = time.monotonic() - start
    write(run / 'decisions.json', answers)
    guard(True)
    levels = guard.levels
    info['battery'] = dict(first=levels[0], minimum=min(levels), last=levels[-1], samples=len(levels))
    info['hashes'] = {f: sha(run / f) for f in ('weights.npy', 'decisions.json', 'battery.jsonl')}
    write(run / 'results.json', info)


if __name__ == '__main__':
    main()
