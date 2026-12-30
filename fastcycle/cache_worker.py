"""Measure caching of frozen activations against matched direct training."""

import gc
import json
import math
import os
import time

import numpy as np

from benchmark_eval.storage import sha, write
from screening.prepare import need
from screening.worker import progress
from slm.artifacts import load_tokenizer

from . import cache_data as data
from . import study_cache as study
from .align_worker import sparse_loss
from .joint_worker import arguments, make_step
from .learning_worker import assess, init, train_events
from .long_worker import model_for
from .recall_data import training_table
from .recall_worker import adapter
from .study_joint import parent
from .study_recall import rate


def prefix(net, x):
    import mlx.core as mx

    h = net.embedding(x)
    for layer in net.blocks[:6]:
        h = layer(h)
    return mx.stop_gradient(h)


def cache_prefix(net, ids, guard):
    import mlx.core as mx

    pieces = []
    encode = mx.compile(lambda x: prefix(net, x))
    for rows in ids:
        for i in range(0, len(rows), 8):
            guard()
            h = encode(mx.array(rows[i : i + 8, :-1]))
            mx.eval(h)
            need(h.dtype == mx.float32 and h.shape[:2] == (8, 127), 'Wrong cache format')
            pieces.append(h)
    cache = mx.concatenate(pieces, axis=0)
    mx.eval(cache)
    return cache


def suffix_loss(net, h, positions, labels, mask):
    import mlx.core as mx
    import mlx.nn as nn

    for layer in net.blocks[6:]:
        h = layer(h)
    h = h.reshape(-1, h.shape[-1])[positions]
    logits = net.embedding.as_linear(net.norm(h))
    loss = nn.losses.cross_entropy(logits, labels, reduction='none')
    return mx.sum(loss * mask) / mx.maximum(mask.sum(), 1)


def train(folder, packed, guard, monitor, notify):
    import mlx.core as mx
    import mlx.optimizers as optim

    from .low_rank import save

    kind, seed = study.spec(folder.name)
    model = adapter(seed)
    net = model.backbone
    net.train()
    need(len(net.blocks) == 12, 'Wrong prefix boundary')
    opt = optim.AdamW(
        learning_rate=study.RECIPE['peak'], betas=[0.9, 0.95], weight_decay=0.01, bias_correction=True
    )
    opt.init(net.trainable_parameters())
    mx.eval(net.parameters(), opt.state)
    start = time.monotonic()
    cache = None
    build = 0.0
    if kind != 'direct':
        cache = cache_prefix(net, packed[0][: (1 if kind == 'fixed' else 4)], guard)
        build = time.monotonic() - start
    step = make_step(net, opt, suffix_loss if cache is not None else sparse_loss)
    tokens = targets = 0
    log = folder / 'steps.jsonl'
    with log.open('x') as out:
        for i, (x, y, indices, frame) in enumerate(data.batches(packed, kind, seed), 1):
            guard()
            with monitor.span('slm.train.main.step'):
                ids, *targets_in = arguments('language', x, y)
                features = mx.array(ids) if cache is None else cache[mx.array(indices) + frame * 240]
                loss, norm = step(mx.array(rate(i)), features, *map(mx.array, targets_in))
                mx.eval(loss, norm, net.trainable_parameters(), opt.state)
            tokens += int(np.count_nonzero(x[:, 1:]))
            targets += int(y.sum())
            need(math.isfinite(loss.item()) and math.isfinite(norm.item()), 'Nonfinite gradient')
            row = dict(
                step=i,
                frame=frame,
                indices=indices,
                loss=loss.item(),
                norm=norm.item(),
                lr=rate(i),
                tokens=tokens,
                targets=targets,
                seconds=time.monotonic() - start,
            )
            out.write(json.dumps(row, allow_nan=False) + '\n')
            if i == 1 or i % 20 == 0:
                out.flush()
                os.fsync(out.fileno())
            notify(row)
    elapsed = time.monotonic() - start
    need(opt.state['step'].item() == study.RECIPE['updates'], 'Bad update count')
    guard()
    path = folder / 'adapter.safetensors'
    save(net, path)
    return dict(
        weights=sha(path),
        steps=sha(log),
        train_seconds=elapsed,
        build_seconds=build,
        cache_bytes=cache.nbytes if cache is not None else 0,
        peak_mib=round(mx.get_peak_memory() / 2**20, 2),
    )


def main():
    monitor = globals()['_slm_perf']
    run, guard, _ = init('cache', study.RECIPE, monitor)
    import mlx.core as mx

    from .low_rank import load

    tok = load_tokenizer(parent())
    qs, answers, _ = data.cohort(tok)
    packed = data.pack(training_table(tok, qs, answers))
    results = {}
    elapsed = 0.0

    def evaluating(name):
        return lambda done, total: progress(
            run, 'cache', arm=name, stage='probe', completed=done, total=total
        )

    for index, name in enumerate(['start', *study.ARMS]):
        guard()
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        folder = run / name
        folder.mkdir(mode=0o700)
        if name == 'start':
            model = model_for(12)
            result = {}
        else:
            notify = train_events(run, 'cache', name, monitor, 5760, (index - 1) * 960, elapsed)
            result = train(folder, packed, guard, monitor, notify)
            elapsed += result['train_seconds']
            guard()
            model = adapter(study.spec(name)[1])
            load(model.backbone, folder / 'adapter.safetensors')
        result['probe'] = assess(model, tok, qs, folder / 'recall.jsonl', guard, evaluating(name), 16)
        results[name] = result
        write(run / 'results.json', results)
        del model
    guard()


if __name__ == '__main__':
    main()
