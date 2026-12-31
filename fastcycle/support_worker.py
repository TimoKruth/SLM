"""Fit on private training records and save every external policy before unlock."""

import argparse
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np

from benchmark_eval.storage import sha, write
from screening.prepare import need
from screening.worker import progress, tick
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import choice_order
from . import study_support as study
from . import support_rank as rank
from .cpu_reserve import Guard
from .long_worker import model_for
from .study_joint import parent


def main():
    monitor = globals()['_slm_perf']
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['support'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    need(
        run == study.RUN
        and monitor.mode == 'light'
        and auth['budget_seconds'] == study.RECIPE['seconds']
        and auth['deadline'] <= study.END,
        'Invalid support plan',
    )
    need(
        all(
            os.environ.get(k) == '1'
            for k in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')
        ),
        'Require single-thread numerical libraries',
    )
    guard = Guard(run, lambda: tick(run, auth), study.END)
    guard()
    stages = {}

    def notice(stage):
        return lambda done, total: progress(run, 'support', stage=stage, completed=done, total=total)

    def save(name, value):
        with (run / name).open('xb') as f:
            np.save(f, value, allow_pickle=False)

    start = time.monotonic()
    counts = Counter()
    blocked = {row['group'] for path in (study.FACTS, study.AUTHORS) for row in read(path)}
    notify = notice('index')
    total = sum(study.panel.source.SPLITS[k] for k in ('train', 'dev'))
    index = rank.Index(rank.documents(guard, lambda i: notify(i, total), counts, blocked), guard)
    need(set(counts) == rank.SOURCES and len(index.docs) > 1000, 'Incomplete document index')
    inventory = dict(documents=len(index.docs), terms=len(index.idf), by_source=counts)
    stages['index'] = time.monotonic() - start
    guard()
    start = time.monotonic()
    rows, base, y = study.training()
    train = rank.matrix(index, [r['prompt'] for r in rows], guard, notice('training'))
    save('training.npy', train)
    stages['training_features'] = time.monotonic() - start
    start = time.monotonic()
    fit, stats = rank.fit(train, base, y, guard, lambda: monitor.span('slm.train.main.step'))
    with (run / 'fit.npz').open('xb') as f:
        np.savez(f, **fit)
    with np.load(run / 'fit.npz', allow_pickle=False) as f:
        fit = dict(f)
    stages['fit'] = time.monotonic() - start
    write(run / 'locked.json', dict(at=time.time(), fit=sha(run / 'fit.npz'), plan=sha(run / 'plan.json')))
    guard()
    inference_start = time.time()
    start = time.monotonic()
    qs = read(run / 'requests.json')
    x = rank.matrix(index, qs, guard, notice('external'))
    del index
    save('external.npy', x)
    stages['external_features'] = time.monotonic() - start
    guard()
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    need(mx.default_device() == mx.cpu, 'CPU required')
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    start = time.monotonic()
    model = model_for(12)
    model.eval()
    scores = choice_order.rank(model, load_tokenizer(parent()), qs, 'dual', guard, notice('orders'))[
        :, :2, :4
    ]
    need(np.isfinite(scores).all(), 'Invalid external scores')
    save('orders.npy', scores)
    write(run / 'choices.json', rank.predict(x, study.base_scores(scores), fit))
    stages['inference'] = time.monotonic() - start
    guard()
    names = ['training.npy', 'fit.npz', 'locked.json', 'external.npy', 'orders.npy', 'choices.json']
    write(
        run / 'results.json',
        dict(
            device='cpu',
            power_digest=sha(run / 'battery.jsonl'),
            models=stats,
            index=inventory,
            stages=stages,
            inference_start=inference_start,
            hashes={k: sha(run / k) for k in names},
        ),
    )


if __name__ == '__main__':
    main()
