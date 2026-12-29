"""Supervised and contrastive continuations with identical examples, padding and compute."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from benchmark_eval.storage import sha, write
from screening.prepare import UPDATES, need
from screening.worker import checkpoint, progress, tick
from tools.screen_report import read

from .study_grounding import ARMS, RECIPE, parent, rate
from .transfer_worker import targets


def reduction(ids, mask):
    idx, labels, weights = targets(ids, mask)
    rows = idx // (ids.shape[1] - 1)
    return idx, labels, (np.arange(len(ids))[:, None] == rows) * weights


def objective(losses, coefficient):
    import mlx.core as mx

    correct = losses[0] + losses[1]
    swapped = losses[2] + losses[3]
    supervised = (correct + mx.sum(losses[4:])) / 6
    return supervised + coefficient * mx.logaddexp(mx.array(0.0), correct - swapped)


def loss_fn(model, x, idx, labels, reducer, coefficient):
    import mlx.nn as nn

    h = model.embedding(x)
    for block in model.blocks:
        h = block(h)
    h = h.reshape(-1, h.shape[-1])[idx]
    logits = model.embedding.as_linear(model.norm(h))
    nll = nn.losses.cross_entropy(logits, labels, reduction='none')
    return objective(reducer @ nll, coefficient)


def fit(run, arm, auth, monitor, data, offset, start):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    from slm.model import LanguageModel, ModelConfig

    mx.random.seed(RECIPE['seed'])
    files = parent()
    need(sha(files.weights) == RECIPE['parent'], 'Parent changed')
    model = LanguageModel(ModelConfig(**files.config))
    model.load_weights(str(files.weights))
    mx.eval(model.parameters())
    model.train()
    opt = optim.AdamW(learning_rate=RECIPE['lr'], betas=[0.9, 0.95], weight_decay=0.1, bias_correction=True)
    opt.init(model.trainable_parameters())
    state = [model.state, opt.state]
    grad_fn = nn.value_and_grad(model, loss_fn)

    def step(x, idx, labels, reducer, coefficient, lr):
        opt.learning_rate = lr
        loss, grads = grad_fn(model, x, idx, labels, reducer, coefficient)
        grads, norm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return loss, norm

    update = mx.compile(step, inputs=state, outputs=state)
    coefficient = ARMS[arm]
    folder = run / arm
    folder.mkdir(mode=0o700)
    log = folder / 'steps.jsonl'
    tokens = target_count = 0
    begin = time.monotonic()
    with log.open('x') as out:
        for i in range(1, UPDATES + 1):
            tick(run, auth)
            ids, mask = data[:, i - 1]
            with monitor.span('slm.train.main.step'):
                idx, y, reducer = reduction(ids, mask)
                loss, norm = update(
                    mx.array(ids[:, :-1].astype(np.int32)),
                    mx.array(idx),
                    mx.array(y),
                    mx.array(reducer),
                    mx.array(coefficient),
                    mx.array(rate(i)),
                )
                mx.eval(model.parameters(), opt.state, loss, norm)
                loss, norm = loss.item(), norm.item()
            need(math.isfinite(loss) and math.isfinite(norm), 'Nonfinite step')
            tokens += int(np.count_nonzero(ids[:, 1:]))
            target_count += int(mask.sum())
            row = dict(
                step=i,
                tokens=tokens,
                targets=target_count,
                coefficient=coefficient,
                lr=rate(i),
                loss=loss,
                norm=norm,
                elapsed=time.monotonic() - begin,
            )
            out.write(json.dumps(row, allow_nan=False) + '\n')
            total = dict(
                row,
                arm=arm,
                step=offset[0] + i,
                tokens=offset[1] + tokens,
                targets=offset[2] + target_count,
                elapsed=time.monotonic() - start,
            )
            monitor.event(total)
            if i == 1 or i % 25 == 0:
                out.flush()
                os.fsync(out.fileno())
                progress(run, 'grounding', **total)
    tick(run, auth)
    path = checkpoint(folder, model, files.config, files.tokenizer)
    write(folder / 'trained.json', dict(last=row, weights=sha(path), journal=sha(log)))
    return total['step'], total['tokens'], total['targets']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['grounding'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    tick(run, auth)
    monitor = globals()['_slm_perf']
    need(monitor.mode == 'light', 'Monitoring required')
    import mlx.core as mx

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    data = np.load(run / 'batches.npy', allow_pickle=False)
    offset = (0, 0, 0)
    start = time.monotonic()
    for arm in ARMS:
        tick(run, auth)
        offset = fit(run, arm, auth, monitor, data, offset, start)
    tick(run, auth)


if __name__ == '__main__':
    main()
