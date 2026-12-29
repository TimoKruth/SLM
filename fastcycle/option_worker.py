"""Train two option scorers under one fixed campaign budget."""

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
from tools.screen_report import read

from .recovery import snapshot
from .study_options import RECIPE, parent, rate


def fit(run, arm, depth, auth, monitor, data, start, offset):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    from slm.model import ModelConfig

    from .option_model import Ranker, loss_fn

    files = parent()
    need(sha(files.weights) == RECIPE['parent'], 'Parent changed')
    mx.random.seed(RECIPE['seed'])
    model = Ranker(ModelConfig(**files.config), depth)
    model.backbone.load_weights(str(files.weights))
    mx.eval(model.parameters())
    model.train()
    opt = optim.AdamW(learning_rate=RECIPE['lr'], betas=[0.9, 0.95], weight_decay=0.1, bias_correction=True)
    opt.init(model.trainable_parameters())
    state = [model.state, opt.state]
    grad = nn.value_and_grad(model, loss_fn)

    def update(ids, labels, lr):
        opt.learning_rate = lr
        loss, grads = grad(model, ids, labels)
        grads, norm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return loss, norm

    step = mx.compile(update, inputs=state, outputs=state)
    folder = run / arm
    folder.mkdir(mode=0o700)
    log = folder / 'steps.jsonl'
    tokens = targets = 0
    begin = time.monotonic()
    with log.open('x') as out:
        for i, (seq, labs, width) in enumerate(zip(*data, strict=True), 1):
            tick(run, auth)
            ids = seq.reshape(-1, int(width))
            with monitor.span('slm.train.main.step'):
                loss, norm = step(
                    mx.array(ids.astype(np.int32)), mx.array(labs[: len(ids)]), mx.array(rate(i))
                )
                mx.eval(model.parameters(), opt.state, loss, norm)
                loss, norm = loss.item(), norm.item()
            need(math.isfinite(loss) and math.isfinite(norm), 'Nonfinite step')
            tokens += int(np.count_nonzero(ids))
            targets += len(ids)
            row = dict(
                step=i,
                lr=rate(i),
                tokens=tokens,
                targets=targets,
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
                targets=offset[2] + targets,
                elapsed=time.monotonic() - start,
            )
            monitor.event(total)
            if i == 1 or i % 25 == 0:
                out.flush()
                os.fsync(out.fileno())
                progress(run, 'options', **total)
            if i % RECIPE['snapshot'] == 0 and i < RECIPE['updates']:
                tick(run, auth)
                snapshot(folder, model, opt, row, auth['plan_sha256'])
    tick(run, auth)
    path = folder / 'ranker.safetensors'
    model.save_weights(str(path))
    write(
        folder / 'trained.json',
        dict(
            last=row,
            depth=depth,
            weights=sha(path),
            journal=sha(log),
            peak_mib=round(mx.get_peak_memory() / 2**20, 2),
        ),
    )
    return total['step'], total['tokens'], total['targets']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['options'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    monitor = globals()['_slm_perf']
    need(monitor.mode == 'light', 'Monitoring required')
    tick(run, auth)
    import mlx.core as mx

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    with np.load(run / 'batches.npz', allow_pickle=False) as batch:
        data = [batch[k] for k in ('ids', 'labels', 'widths')]
    start = time.monotonic()
    offset = (0, 0, 0)
    for index, arm in enumerate(RECIPE['arms']):
        tick(run, auth)
        mx.reset_peak_memory()
        offset = fit(
            run, arm, RECIPE['depth'], auth, monitor, (data[0][index], data[1][index], data[2]), start, offset
        )
    tick(run, auth)


if __name__ == '__main__':
    main()
