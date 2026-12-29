"""Fit isolated examples with one unit of loss mass per answer."""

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

from .align_worker import pack_targets, sparse_loss
from .study_transfer import RECIPE, parent


def targets(ids, mask):
    idx, labels, active = pack_targets(ids, mask)
    lengths = mask[:, 1:].sum(axis=1)
    need(np.all(lengths > 0), 'Empty answer')
    return idx, labels, active / lengths[idx // (ids.shape[1] - 1)].astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['transfer'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    tick(run, auth)
    monitor = globals()['_slm_perf']
    need(monitor.mode == 'light', 'Monitoring required')
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    from slm.model import LanguageModel, ModelConfig

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    mx.random.seed(RECIPE['seed'])
    files = parent()
    need(sha(files.weights) == RECIPE['parent'], 'Parent changed')
    model = LanguageModel(ModelConfig(**files.config))
    model.load_weights(str(files.weights))
    mx.eval(model.parameters())
    folder = run / 'candidate'
    folder.mkdir(mode=0o700)
    data = np.load(run / 'train.npy', allow_pickle=False)
    batch = RECIPE['batch']
    opt = optim.AdamW(learning_rate=RECIPE['lr'], betas=[0.9, 0.95], weight_decay=0.1, bias_correction=True)
    opt.init(model.trainable_parameters())
    model.train()
    state = [model.state, opt.state]
    grad_fn = nn.value_and_grad(model, sparse_loss)

    def step(x, idx, labels, mask, lr):
        opt.learning_rate = lr
        loss, grads = grad_fn(model, x, idx, labels, mask)
        grads, norm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return loss, norm

    update = mx.compile(step, inputs=state, outputs=state)
    start = time.monotonic()
    with (folder / 'steps.jsonl').open('x') as out:
        for i in range(1, UPDATES + 1):
            tick(run, auth)
            ids, mask = data[:, batch * (i - 1) : batch * i]
            lr = RECIPE['lr'] * min(1.0, i / RECIPE['warmup'])
            with monitor.span('slm.train.main.step'):
                idx, y, m = targets(ids, mask)
                loss, norm = update(
                    mx.array(ids[:, :-1].astype(np.int32)),
                    mx.array(idx),
                    mx.array(y),
                    mx.array(m),
                    mx.array(lr),
                )
                mx.eval(model.parameters(), opt.state, loss, norm)
                loss, norm = loss.item(), norm.item()
            need(math.isfinite(loss) and math.isfinite(norm), 'Nonfinite step')
            row = dict(step=i, lr=lr, loss=loss, norm=norm, elapsed=time.monotonic() - start)
            out.write(json.dumps(row) + '\n')
            monitor.event(row)
            if i == 1 or i % 25 == 0:
                out.flush()
                os.fsync(out.fileno())
                progress(run, 'transfer', **row)
    tick(run, auth)
    path = checkpoint(folder, model, files.config, files.tokenizer)
    write(folder / 'trained.json', dict(last=row, weights=sha(path), journal=sha(folder / 'steps.jsonl')))
    tick(run, auth)


if __name__ == '__main__':
    main()
