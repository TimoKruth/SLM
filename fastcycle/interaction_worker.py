"""Four CPU fits with masked token alignment and order checks."""

import argparse
import gc
import hashlib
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

from . import interaction_head as head
from . import study_interaction as study
from .cpu_reserve import Guard
from .joint_worker import make_step
from .learning_worker import train_events
from .long_worker import model_for


def train(folder, table, arrays, monitor, guard, notify):
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    seed = study.seed_for(folder.name)
    mx.random.seed(seed)
    layer = head.create(folder.name.startswith('attention'))
    opt = optim.AdamW(
        learning_rate=study.RECIPE['rate'], betas=[0.9, 0.95], weight_decay=0.01, bias_correction=True
    )
    opt.init(layer.trainable_parameters())
    mx.eval(layer.parameters(), opt.state)
    initial = hashlib.sha256(
        b''.join(np.array(v).tobytes() for _, v in sorted(tree_flatten(layer.parameters())))
    ).hexdigest()
    step = make_step(layer, opt, head.objective)
    log = folder / 'steps.jsonl'
    n = len(arrays[0])
    tokens = targets = 0
    lengths = np.count_nonzero(arrays[0], axis=1) + np.count_nonzero(arrays[1], axis=(1, 2))
    losses = []
    total = 0.0
    start = time.monotonic()
    with log.open('x') as out:
        for i, idx in enumerate(study.batches(seed, n), 1):
            guard()
            with monitor.span('slm.train.main.step'):
                value, norm = step(mx.array(study.RECIPE['rate']), table, *(mx.array(a[idx]) for a in arrays))
                mx.eval(value, norm, layer.parameters(), opt.state)
            tokens += int(lengths[idx].sum())
            targets += len(idx)
            need(math.isfinite(value.item()) and math.isfinite(norm.item()), 'Invalid update')
            row = dict(
                step=i,
                indices=idx.tolist(),
                tokens=tokens,
                targets=targets,
                seconds=time.monotonic() - start,
                loss=value.item(),
                norm=norm.item(),
            )
            out.write(json.dumps(row, allow_nan=False) + '\n')
            total += len(idx) * value.item()
            if targets % n == 0:
                losses.append(total / n)
                total = 0.0
            if i == 1 or i % 20 == 0 or targets % n == 0:
                out.flush()
                os.fsync(out.fileno())
            notify(row)
    seconds = time.monotonic() - start
    need(opt.state['step'].item() == study.RECIPE['updates'], 'Update mismatch')
    guard()
    path = folder / 'head.safetensors'
    layer.save_weights(str(path))
    return dict(
        seconds=seconds,
        loss=losses,
        init=initial,
        steps=sha(log),
        weights=sha(path),
        peak_mib=round(mx.get_peak_memory() / 2**20, 2),
    )


def assess(folder, table, arrays, guard):
    import mlx.core as mx

    start = time.monotonic()
    layer = head.create(folder.name.startswith('attention'))
    layer.load_weights(str(folder / 'head.safetensors'))
    layer.eval()
    s, o = arrays
    results = []
    for i in range(0, len(s), 64):
        guard()
        stem = mx.array(s[i : i + 64])
        options = mx.array(o[i : i + 64])
        first = layer(table, stem, options)
        reverse = layer(table, stem, options[:, ::-1, :])[:, ::-1]
        scores = np.array(mx.stack([first, reverse]))
        need(np.max(np.abs(scores[0] - scores[1])) <= 1e-5, 'Order dependence')
        results.append(scores)
        progress(
            folder.parent,
            'interaction',
            arm=folder.name,
            stage='probe',
            completed=min(i + 64, len(s)),
            total=len(s),
        )
    scores = np.concatenate(results, axis=1)
    path = folder / 'corrections.npy'
    with path.open('xb') as f:
        np.save(f, scores, allow_pickle=False)
    return dict(
        scores=sha(path),
        max_error=float(np.abs(scores[0] - scores[1]).max()),
        evaluation_seconds=time.monotonic() - start,
    ), scores[0]


def main():
    monitor = globals()['_slm_perf']
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['interaction'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    need(
        run == study.RUN
        and monitor.mode == 'light'
        and auth['budget_seconds'] == study.RECIPE['seconds']
        and auth['deadline'] <= study.END,
        'Invalid interaction plan',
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

    start = time.monotonic()
    tok = load_tokenizer(study.prior.parent())
    rows = study.prior.examples(study.TRAIN)
    cov = read(run / 'plan.json')['coverage']

    def prepare(name, questions):
        guard()
        s, o, stats = head.pack(tok, questions)
        need(stats == cov[name], 'Changed layout')
        guard()
        return s, o

    arrays = (
        *prepare('train', [r['prompt'] for r in rows]),
        study.logits('train'),
        np.array([r['target'] for r in rows], dtype=np.int32),
    )
    dev = prepare('eval', read(study.DEV))
    net = model_for(12).backbone
    table = mx.array(head.tables(np.array(net.embedding.weight)))
    mx.eval(table)
    need(mx.all(mx.isfinite(table)).item(), 'Invalid embedding')
    del net
    setup = time.monotonic() - start
    elapsed = 0.0
    fits, corrections = {}, {}
    for i, name in enumerate(study.ARMS):
        guard()
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        folder = run / name
        folder.mkdir(mode=0o700)
        notify = train_events(
            run, 'interaction', name, monitor, study.TOTAL, i * study.RECIPE['updates'], elapsed
        )
        fit = train(folder, table, arrays, monitor, guard, notify)
        elapsed += fit['seconds']
        details, corrections[name] = assess(folder, table, dev, guard)
        fits[name] = dict(**fit, **details)
        write(run / 'results.json', dict(fits=fits, setup=setup))
    guard()
    path = run / 'choices.json'
    write(path, head.decisions(study.logits('eval'), corrections))
    write(
        run / 'results.json',
        dict(
            fits=fits, setup=setup, choices=sha(path), device='cpu', power_digest=sha(run / 'battery.jsonl')
        ),
    )


if __name__ == '__main__':
    main()
