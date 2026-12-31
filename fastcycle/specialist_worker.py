"""Fit both CPU heads before processing sealed-panel prompts. No grading in this worker."""

import argparse
import os
import random
import time
from pathlib import Path

import numpy as np

from benchmark_eval.storage import sha, write
from screening.prepare import need
from screening.worker import progress, tick
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import lexical, specialist
from . import study_specialists as study
from .choice_order import rank
from .cpu_reserve import Guard
from .long_worker import model_for
from .options import parse_options
from .study_joint import parent


def fit(run, monitor, guard):
    recipe = study.RECIPE
    counts = read(run / 'plan.json')['coverage']['training']
    features = {n: [] for n in specialist.SIZES}
    start = time.monotonic()
    with monitor.span('specialists.features'):
        for i, (n, parsed, row) in enumerate(study.included()):
            if i % 512 == 0:
                guard()
                progress(run, 'specialists', stage='features', completed=i, total=sum(counts.values()))
            features[n].append((list(lexical.features(parsed)), row['target']))
    elapsed = time.monotonic() - start
    heads = {}
    info = {}
    for size, seed in zip(specialist.SIZES, recipe['seeds'], strict=True):
        guard()
        data = features.pop(size)
        n = len(data)
        need(n == counts[str(size)], 'Specialist exposure mismatch')
        w = np.zeros(lexical.WIDTH)
        acc = np.full_like(w, recipe['initial'])
        rng = random.Random(seed)
        ids = list(range(n))
        steps = 0
        losses = []
        start = time.monotonic()
        for _ in range(recipe['epochs']):
            rng.shuffle(ids)
            total = 0
            for offset in range(0, n, recipe['batch']):
                guard()
                rows = [data[i] for i in ids[offset : offset + recipe['batch']]]
                with monitor.span('slm.train.main.step'):
                    loss = lexical.update(w, acc, rows, recipe['rate'])
                total += loss * len(rows)
                steps += 1
            losses.append(total / n)
        path = run / f'head-{size}.npy'
        with path.open('xb') as f:
            np.save(f, w, allow_pickle=False)
        heads[size] = specialist.load(path)
        need(np.array_equal(w, heads[size]), 'Specialist reload drift')
        info[str(size)] = dict(
            rows=n, steps=steps, loss=losses, weights=sha(path), seconds=time.monotonic() - start
        )
    return heads, dict(fits=info, feature_seconds=elapsed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['specialists'], required=True)
    run = parser.parse_args().run
    monitor = globals()['_slm_perf']
    auth = read(run / 'authorization.json')
    need(
        run == study.RUN
        and monitor.mode == 'light'
        and auth['deadline'] <= study.END
        and auth['budget_seconds'] == study.RECIPE['seconds'],
        'Invalid launch',
    )
    need(
        all(
            os.environ.get(k) == '1'
            for k in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS')
        ),
        'Single-thread math required',
    )
    guard = Guard(run, lambda: tick(run, auth), study.END)
    guard()
    heads, meta = fit(run, monitor, guard)
    guard()
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    mx.reset_peak_memory()
    need(mx.default_device() == mx.cpu, 'CPU required')
    model = model_for(12)
    tok = load_tokenizer(parent())
    prompts = read(run / 'requests.json')

    def notify(i, n):
        progress(run, 'specialists', stage='rank', completed=i, total=n)

    start = time.monotonic()
    with monitor.span('specialists.rank'):
        logits = rank(model, tok, prompts, 'dual', guard, notify)[:, :2, :]
    meta.update(
        rank_seconds=time.monotonic() - start,
        evaluations=len(prompts) * 2,
        peak_mib=mx.get_peak_memory() / 2**20,
    )
    with (run / 'dual.npy').open('xb') as out:
        np.save(out, logits, allow_pickle=False)
    answers = []
    start = time.monotonic()
    for i, (p, s) in enumerate(zip(prompts, logits, strict=True)):
        if i % 64 == 0:
            guard()
        parsed = parse_options(p)
        answers.append(dict(index=i, **specialist.apply(heads, parsed, s[:, : len(parsed.texts)])))
    meta['correction_seconds'] = time.monotonic() - start
    write(run / 'decisions.json', answers)
    guard()
    write(
        run / 'results.json',
        dict(
            **meta,
            device='cpu',
            dual=sha(run / 'dual.npy'),
            predictions=sha(run / 'decisions.json'),
            power_digest=sha(run / 'battery.jsonl'),
        ),
    )


if __name__ == '__main__':
    main()
