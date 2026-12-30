"""Insert residual identities, continue all weights, and measure forgetting at fixed updates."""

import argparse
import gc
import json
import math
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmark_eval.storage import sha, write
from screening.prepare import need
from screening.worker import progress
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import gap
from .joint_batch import batch
from .joint_worker import arguments, make_step
from .study_depth import RECIPE, parameters, parent


def expand(model, layers):
    import mlx.core as mx

    from slm.model import Block

    net = model.backbone
    cfg = net.config
    need(layers >= cfg.layers == len(net.blocks), 'Invalid model depth')
    extra = []
    for _ in range(layers - cfg.layers):
        block = Block(cfg)
        block.attn.out.weight = mx.zeros_like(block.attn.out.weight)
        block.down.weight = mx.zeros_like(block.down.weight)
        extra.append(block)
    net.blocks = net.blocks[: model.causal] + extra + net.blocks[model.causal :]
    model.causal += len(extra)
    net.config = replace(cfg, layers=layers)


def evaluate(model, tok, questions, folder, step, guard):
    path = folder / f'{step}.jsonl'
    model.eval()
    with path.open('x') as out:
        for i in range(0, len(questions), 8):
            guard()
            start = time.monotonic()
            responses = batch(model, tok, questions[i : i + 8], guard)
            elapsed = time.monotonic() - start
            out.write(json.dumps(dict(offset=i, seconds=elapsed, outputs=responses), allow_nan=False) + '\n')
            out.flush()
            os.fsync(out.fileno())
            if i % 80 == 0:
                progress(folder.parent, 'depth', arm=folder.name, update=step, assessed=i + len(responses))
    model.train()
    return dict(count=len(questions), sha256=sha(path))


def fit(run, seed, layers, monitor, guard, offset, started):
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    from slm.model import ModelConfig

    from .joint_model import JointModel, language_objective

    mx.random.seed(seed)
    files = parent()
    tok = load_tokenizer(files)
    model = JointModel(ModelConfig(**files.config), 4)
    model.load_weights(str(gap.WEIGHTS))
    expand(model, layers)
    mx.eval(model.parameters())
    count = sum(x.size for _, x in tree_flatten(model.parameters()))
    need(count == parameters(layers), 'Unexpected size')
    model.train()
    opt = optim.AdamW(learning_rate=RECIPE['lr'], betas=[0.9, 0.95], weight_decay=0.1, bias_correction=True)
    opt.init(model.trainable_parameters())
    update = make_step(model, opt, language_objective)
    prompts = read(run / 'prompts.json')
    data = np.load(run / f'{seed}.npy', allow_pickle=False)
    folder = run / f'{layers}-{seed}'
    folder.mkdir(mode=0o700)
    history = []
    tokens = targets = 0
    elapsed = 0.0
    result = dict(parameters=count)
    for i, (ids, mask) in enumerate(zip(*data, strict=True), 1):
        guard()
        lr = RECIPE['lr'] * min(1, i / 30) * min(1, (301 - i) / 100)
        t = time.monotonic()
        with monitor.span('slm.train.main.step'):
            loss, norm = update(mx.array(lr), *map(mx.array, arguments('language', ids, mask)))
            mx.eval(loss, norm, model.parameters(), opt.state)
        elapsed += time.monotonic() - t
        need(math.isfinite(loss.item()) and math.isfinite(norm.item()), 'Nonfinite gradient or loss')
        tokens += int(np.count_nonzero(ids[:, 1:]))
        targets += int(mask.sum())
        history.append(
            dict(step=i, lr=lr, loss=loss.item(), norm=norm.item(), tokens=tokens, targets=targets)
        )
        row = dict(step=offset + i, loss=loss.item(), elapsed=time.monotonic() - started)
        monitor.event(row)
        if i == 1 or i % 20 == 0:
            progress(run, 'depth', arm=folder.name, total=1800, **row)
        if i % RECIPE['check_every'] == 0:
            qs = prompts['questions']
            if i < RECIPE['updates']:
                qs = [qs[j] for j in prompts['probe']]
            result[str(i)] = evaluate(model, tok, qs, folder, i, guard)
    guard()
    need(opt.state['step'].item() == RECIPE['updates'], 'Missing updates')
    path = folder / 'model.safetensors'
    model.save_weights(str(path))
    write(folder / 'steps.json', history)
    return dict(
        **result,
        weights=sha(path),
        steps=sha(folder / 'steps.json'),
        train_seconds=round(elapsed, 4),
        peak_mib=round(mx.get_peak_memory() / 2**20, 2),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['depth'], required=True)
    run = parser.parse_args().run
    monitor = globals()['_slm_perf']
    guard = gap.init(run, 'depth', RECIPE['seconds'], monitor)
    import mlx.core as mx

    result = {}
    started = time.monotonic()
    for seed, order in zip(gap.SEEDS, [RECIPE['layers'], RECIPE['layers'][::-1]], strict=True):
        for layers in order:
            guard()
            gc.collect()
            mx.clear_cache()
            mx.reset_peak_memory()
            start = time.monotonic()
            item = fit(run, seed, layers, monitor, guard, 300 * len(result), started)
            result[f'{layers}-{seed}'] = dict(**item, seconds=round(time.monotonic() - start, 3))
            write(run / 'final.json', result)
            guard()


if __name__ == '__main__':
    main()
