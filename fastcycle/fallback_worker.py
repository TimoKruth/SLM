"""Fit isolated low-rank projections and generate the unsupported development subset once."""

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

from .align_worker import greedy_generate, sparse_loss
from .joint_worker import arguments, make_step
from .recovery import snapshot
from .study_fallback import RECIPE, joint, rate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['fallback'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    monitor = globals()['_slm_perf']
    tick(run, auth)
    need(monitor.mode == 'light', 'Monitoring required')
    import mlx.core as mx
    import mlx.optimizers as optim

    from slm.model import ModelConfig

    from .joint_model import JointModel
    from .low_rank import attach, load, save

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    mx.random.seed(RECIPE['seed'])
    files = joint.training.parent()
    tok = load_tokenizer(files)
    need(sha(joint.WEIGHTS) == RECIPE['endpoint'], 'Endpoint changed')
    model = JointModel(ModelConfig(**files.config), joint.RECIPE['depth'])
    model.load_weights(str(joint.WEIGHTS))
    net = model.backbone
    mx.eval(net.parameters())
    count = attach(net, RECIPE['depth'], RECIPE['rank'])
    need(count == RECIPE['parameters'], 'Unexpected trainable parameters')
    net.train()
    opt = optim.AdamW(learning_rate=RECIPE['lr'], betas=[0.9, 0.95], weight_decay=0.01, bias_correction=True)
    opt.init(net.trainable_parameters())
    step = make_step(net, opt, sparse_loss)
    folder = run / 'adapter'
    folder.mkdir(mode=0o700)
    log = folder / 'steps.jsonl'
    tokens = target_count = 0
    data = np.load(run / 'data.npy', allow_pickle=False)
    start = time.monotonic()
    with log.open('x') as out:
        for i, (ids, labels) in enumerate(zip(*data, strict=True), 1):
            tick(run, auth)
            with monitor.span('slm.train.main.step'):
                args = arguments('language', ids, labels)
                loss, norm = step(mx.array(rate(i)), *map(mx.array, args))
                mx.eval(net.trainable_parameters(), opt.state, loss, norm)
                loss, norm = loss.item(), norm.item()
            need(math.isfinite(loss) and math.isfinite(norm), 'Nonfinite step')
            tokens += int(np.count_nonzero(ids[:, 1:]))
            target_count += int(labels.sum())
            row = dict(
                step=i,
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
                progress(run, 'fallback', **row)
            if i % 1000 == 0:
                tick(run, auth)
                snapshot(folder, net, opt, row, auth['plan_sha256'])
    tick(run, auth)
    path = folder / 'adapter.safetensors'
    save(net, path)
    load(net, path)
    net.eval()
    prompts = read(run / 'prompts.json')
    journal = run / 'answers.jsonl'
    with journal.open('x') as out:
        for j, q in enumerate(prompts):
            tick(run, auth)
            begin = time.monotonic()
            deadline = min(auth['deadline'], time.time() + RECIPE['task_seconds'])
            result = greedy_generate(net, tok, q, 256, deadline)
            elapsed = time.monotonic() - begin
            tick(run, auth)
            need(time.time() < deadline and elapsed < RECIPE['task_seconds'], 'Task deadline')
            out.write(json.dumps(dict(index=j, seconds=elapsed, **result), allow_nan=False) + '\n')
            if j % 10 == 0 or j + 1 == len(prompts):
                out.flush()
                os.fsync(out.fileno())
                progress(run, 'fallback', completed=j + 1, total=len(prompts))
    write(
        run / 'final.json',
        dict(
            last=row,
            weights=sha(path),
            journal=sha(log),
            answers=sha(journal),
            parameters=count,
            peak_mib=round(mx.get_peak_memory() / 2**20, 2),
        ),
    )
    tick(run, auth)


if __name__ == '__main__':
    main()
