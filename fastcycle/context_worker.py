"""One monitored pass per option order, two CPU fits and private development decisions."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from benchmark_eval.storage import sha, write
from screening.prepare import need
from screening.worker import progress, tick
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import context_choice as head
from . import study_context as study
from .cpu_reserve import Guard
from .long_worker import model_for
from .options import encode_options, parse_options


def fit(run, seed, name, x, base, targets, guard, monitor, stream, offset, elapsed):
    rng = np.random.default_rng(seed)
    params = head.initial(rng)
    moments = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    step = 0
    start = time.monotonic()
    losses = []
    for epoch in range(3):
        order = rng.permutation(len(x))
        total = 0.0
        for i in range(0, len(order), 64):
            guard()
            idx = order[i : i + 64]
            step += 1
            with monitor.span('slm.train.main.step'):
                loss, grads = head.gradient(x[idx], base[idx], targets[idx], params)
                need(math.isfinite(loss), 'Nonfinite training loss')
                head.adam(params, grads, moments, step)
            stream.write(
                json.dumps(dict(seed=seed, step=step, indices=idx.tolist(), loss=loss), allow_nan=False)
                + '\n'
            )
            total += len(idx) * loss
            if step % 50 == 0 or i + len(idx) == len(order):
                stream.flush()
                os.fsync(stream.fileno())
                progress(
                    run,
                    'context',
                    stage='fit',
                    arm=name,
                    epoch=epoch + 1,
                    step=offset + step,
                    elapsed=elapsed + time.monotonic() - start,
                )
        losses.append(total / len(x))
    seconds = time.monotonic() - start
    path = run / (name + '.npz')
    with path.open('xb') as f:
        np.savez(f, left=params[0], right=params[1])
    return dict(steps=step, seconds=seconds, loss=losses, weight_bytes=sum(p.nbytes for p in params))


def main():
    monitor = globals()['_slm_perf']
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['context'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    need(
        run == study.RUN
        and monitor.mode == 'light'
        and auth['budget_seconds'] == study.RECIPE['seconds']
        and auth['deadline'] <= study.END,
        'Invalid context plan',
    )
    need(
        all(
            os.environ.get(k) == '1'
            for k in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')
        ),
        'Single-thread math required',
    )
    guard = Guard(run, lambda: tick(run, auth), study.END)
    guard()
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    need(mx.default_device() == mx.cpu, 'CPU required')
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    model = model_for(12)
    model.eval()
    tok = load_tokenizer(study.parent())
    metrics = {}

    def encode(stage, qs):
        def notify(count, total):
            progress(run, 'context', stage=stage, completed=count, total=total)

        guard()
        start = time.monotonic()
        examples = []
        for i, q in enumerate(qs):
            if i % 256 == 0:
                guard()
            examples.append(encode_options(tok, parse_options(q)))
        path = run / (stage + '.npy')
        need(not path.exists() and all(examples), 'Missing or previously encoded examples')
        with monitor.span('context.encode'):
            base, padded = head.extract(model, examples, path, guard, notify)
        with (run / (stage + '-logits.npy')).open('xb') as out:
            np.save(out, base, allow_pickle=False)
        metrics[stage] = dict(
            rows=len(qs), padded=padded, seconds=time.monotonic() - start, bytes=path.stat().st_size
        )
        return np.load(path, mmap_mode='r', allow_pickle=False), base

    rows = study.examples(run / 'train.jsonl')
    targets = np.array([r['target'] for r in rows])
    matrix, logits = encode('train', [r['prompt'] for r in rows])
    elapsed = 0.0
    steps = 0
    names = study.ARMS[1:3]
    with (run / 'trace.jsonl').open('x') as out:
        for seed, name in zip(study.RECIPE['seeds'], names, strict=True):
            result = fit(run, seed, name, matrix, logits, targets, guard, monitor, out, steps, elapsed)
            metrics[name] = result
            steps += result['steps']
            elapsed += result['seconds']
    del rows, matrix, targets, logits
    x, base = encode('eval', read(study.REQUESTS))
    corrections = []
    for name in names:
        guard()
        with np.load(run / (name + '.npz'), allow_pickle=False) as saved:
            corrections.append(head.forward(x, [saved['left'], saved['right']])[1])
    write(run / 'choices.json', head.decisions(base, *corrections))
    hashes = {}
    for name in (
        'train.npy',
        'eval.npy',
        'train-logits.npy',
        'eval-logits.npy',
        'choices.json',
        'first.npz',
        'second.npz',
        'trace.jsonl',
    ):
        guard()
        hashes[name] = sha(run / name)
    guard()
    write(
        run / 'results.json',
        dict(fit=metrics, steps=steps, hashes=hashes, device='cpu', power_digest=sha(run / 'battery.jsonl')),
    )


if __name__ == '__main__':
    main()
