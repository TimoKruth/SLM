"""One fixed multitask schedule and one optimizer shared by all objectives."""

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
from .study_joint import RECIPE, batches, parent, rate
from .transfer_worker import targets


def make_step(model, opt, objective):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    grad = nn.value_and_grad(model, objective)
    state = [model.state, opt.state]

    def step(lr, *args):
        opt.learning_rate = lr
        loss, grads = grad(model, *args)
        grads, norm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return loss, norm

    return mx.compile(step, inputs=state, outputs=state)


def arguments(task, ids, labels):
    if task == 'language':
        return ids[:, :-1].astype(np.int32), *targets(ids, labels)
    return ids.astype(np.int32), labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['joint'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    monitor = globals()['_slm_perf']
    tick(run, auth)
    need(monitor.mode == 'light', 'Monitoring required')
    import mlx.core as mx
    import mlx.optimizers as optim

    from slm.model import ModelConfig

    from .joint_model import OBJECTIVES, JointModel

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    mx.random.seed(RECIPE['seed'])
    files = parent()
    need(sha(files.weights) == RECIPE['parent'], 'Parent changed')
    model = JointModel(ModelConfig(**files.config), RECIPE['depth'])
    model.backbone.load_weights(str(files.weights))
    mx.eval(model.parameters())
    model.train()
    opt = optim.AdamW(learning_rate=RECIPE['lr'], betas=[0.9, 0.95], weight_decay=0.1, bias_correction=True)
    opt.init(model.trainable_parameters())
    steps = {k: make_step(model, opt, v) for k, v in OBJECTIVES.items()}
    folder = run / 'model'
    folder.mkdir(mode=0o700)
    log = folder / 'steps.jsonl'
    tokens = target_count = 0
    start = time.monotonic()
    with log.open('x') as out:
        for i, (task, ids, labels, n, t) in enumerate(batches(run), 1):
            tick(run, auth)
            with monitor.span('slm.train.main.step'):
                args = arguments(task, ids, labels)
                loss, norm = steps[task](mx.array(rate(i)), *map(mx.array, args))
                mx.eval(model.parameters(), opt.state, loss, norm)
                loss, norm = loss.item(), norm.item()
            need(math.isfinite(loss) and math.isfinite(norm), 'Nonfinite step')
            tokens += n
            target_count += t
            row = dict(
                step=i,
                objective=task,
                lr=rate(i),
                tokens=tokens,
                targets=target_count,
                loss=loss,
                norm=norm,
                elapsed=time.monotonic() - start,
            )
            out.write(json.dumps(row, allow_nan=False) + '\n')
            monitor.event(row)
            if i == 1 or i % 25 == 0:
                out.flush()
                os.fsync(out.fileno())
                progress(run, 'joint', **row)
            if i % RECIPE['snapshot'] == 0 and i < sum(RECIPE['updates'].values()):
                tick(run, auth)
                snapshot(folder, model, opt, row, auth['plan_sha256'])
    tick(run, auth)
    need(opt.state['step'].item() == sum(RECIPE['updates'].values()), 'Optimizer schedule mismatch')
    path = folder / 'joint.safetensors'
    model.save_weights(str(path))
    write(
        folder / 'trained.json',
        dict(last=row, weights=sha(path), journal=sha(log), peak_mib=round(mx.get_peak_memory() / 2**20, 2)),
    )
    tick(run, auth)


if __name__ == '__main__':
    main()
