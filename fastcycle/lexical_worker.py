"""One monitored CPU fit. Evaluation reads prompts and logits, never a development key."""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np

from benchmark_eval.storage import sha, write
from screening.prepare import need
from screening.worker import progress, tick
from tools.screen_report import read

from . import lexical
from . import study_lexical as study
from .options import parse_options
from .power_budget import sample


def safe(row, starting):
    return (
        row['continuous']
        and row['samples'] >= 4
        and row['seconds'] >= 180
        and row['ac']
        and row['normal']
        and (
            row['percent'] >= 25 and row['flow_w'] >= -2 and row['delta_points'] >= 0
            if starting
            else row['percent'] > 20 and row['flow_w'] >= -5
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['lexical'], required=True)
    run = parser.parse_args().run
    monitor = globals()['_slm_perf']
    auth = read(run / 'authorization.json')
    recipe = study.RECIPE
    need(
        run == study.RUN
        and monitor.mode == 'light'
        and auth['deadline'] <= study.END
        and auth['budget_seconds'] == recipe['seconds'],
        'Invalid launch',
    )
    need(
        all(
            os.environ.get(k) == '1'
            for k in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS')
        ),
        'Require single-thread CPU',
    )
    next_check = 0
    levels = []

    def guard(force=False):
        nonlocal next_check
        tick(run, auth)
        if force or time.monotonic() >= next_check:
            row = sample(time.time())
            with (run / 'battery.jsonl').open('a') as out:
                out.write(json.dumps(dict(**row, at=time.time())) + '\n')
            need(safe(row, not levels), 'Battery guard')
            levels.append(row['percent'])
            next_check = time.monotonic() + 10

    guard()
    items = []
    start = time.monotonic()
    n = read(run / 'plan.json')['coverage']['training']
    with monitor.span('lexical.features'), (run / 'train.jsonl').open() as stream:
        for i, line in enumerate(stream):
            if i % 1024 == 0:
                guard()
                progress(run, 'lexical', stage='features', completed=i, total=n)
            r = json.loads(line)
            items.append((list(lexical.features(parse_options(r['prompt']))), r['target']))
    need(len(items) == n, 'Missing training example')
    build = time.monotonic() - start
    weights = np.zeros(lexical.WIDTH)
    accum = np.full_like(weights, recipe['initial'])
    indices = list(range(n))
    rng = random.Random(recipe['seed'])
    step = 0
    losses = []
    train = time.monotonic()
    for epoch in range(recipe['epochs']):
        rng.shuffle(indices)
        total = 0
        for offset in range(0, n, recipe['batch']):
            guard()
            group = [items[i] for i in indices[offset : offset + recipe['batch']]]
            with monitor.span('slm.train.main.step'):
                loss = lexical.update(weights, accum, group, recipe['rate'])
            step += 1
            total += len(group) * loss
            if step % 100 == 0 or offset + len(group) == n:
                progress(
                    run, 'lexical', stage='fit', step=step, epoch=epoch + 1, elapsed=time.monotonic() - train
                )
        losses.append(total / n)
    elapsed = time.monotonic() - train
    del items, accum
    need(np.isfinite(weights).all(), 'Invalid weights')
    with (run / 'weights.npy').open('xb') as out:
        np.save(out, weights, allow_pickle=False)
    restored = np.load(run / 'weights.npy', allow_pickle=False)
    need(np.array_equal(restored, weights), 'Reload mismatch')
    scores = np.load(study.SCORES, allow_pickle=False)
    answers = []
    predict = time.monotonic()
    with monitor.span('lexical.score'):
        for i, (prompt, s) in enumerate(zip(read(run / 'requests.json'), scores, strict=True)):
            if i % 64 == 0:
                guard()
                progress(run, 'lexical', stage='choices', completed=i, total=len(scores))
            item = parse_options(prompt)
            values = lexical.predict(restored, item)
            choices = lexical.decisions(s[:2, : len(values)], values)
            answers.append(dict(index=i, logits=values.tolist(), choices=choices))
    score_time = time.monotonic() - predict
    write(run / 'decisions.json', answers)
    guard(True)
    write(
        run / 'results.json',
        dict(
            steps=step,
            rows=n,
            training_loss=losses,
            feature_seconds=build,
            train_seconds=elapsed,
            choice_seconds=score_time,
            weight_bytes=restored.nbytes,
            nonzero=int(np.count_nonzero(restored)),
            battery=dict(first=levels[0], minimum=min(levels), last=levels[-1], samples=len(levels)),
            hashes={f: sha(run / f) for f in ('weights.npy', 'decisions.json', 'battery.jsonl')},
        ),
    )


if __name__ == '__main__':
    main()
