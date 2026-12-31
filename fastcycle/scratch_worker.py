"""Fresh causal training. No parent model or resume code path."""

import argparse
import json
import math
import os
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np

from benchmark_eval.storage import write
from screening.prepare import DATA, need
from screening.worker import progress, tick
from tools.screen_report import read

from .power_budget import Pacer
from .scratch_data import sampler
from .study_scratch import END, PHASE, RECIPE, RESERVE, RUN, rate


class Cutoff(Exception):
    """Stop updates while there is still time to publish a complete checkpoint."""


def boundary(run, auth):
    tick(run, auth)
    if min(END - time.time(), auth['end_monotonic'] - time.monotonic()) <= RESERVE:
        raise Cutoff


def development(model, run, guard):
    import mlx.core as mx
    import mlx.nn as nn

    dev = sampler(run, 'dev', RECIPE['eval_seed'])
    values = {}
    model.eval()
    try:
        for name in dev.names:
            total = count = 0
            for _ in range(RECIPE['eval_batches']):
                guard()
                x, y, _, answer = dev.batch(RECIPE['batch_size'], name)
                loss = nn.losses.cross_entropy(model(mx.array(x)), mx.array(y), reduction='none')
                total += mx.sum(loss * mx.array(answer)).item()
                count += int(answer.sum())
            need(math.isfinite(total) and count > 0, 'Invalid development loss')
            values[name] = dict(answer_loss=total / count, answer_tokens=count)
    finally:
        model.train()
    return dict(sources=values, macro_answer_loss=float(np.mean([v['answer_loss'] for v in values.values()])))


def train(run, auth, monitor):
    from .power_budget import action, sample

    need(action(sample(time.time()), starting=True) == 'run', 'Power changed before initialization')
    boundary(run, auth)
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    from slm.model import LanguageModel, ModelConfig
    from slm.optimization import make_training_step
    from slm.train import checkpoint

    folder = run / 'model'
    folder.mkdir(mode=0o700)
    seed = RECIPE['seed']
    train_data = sampler(run, 'train', seed)
    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(32 * 2**30)
    mx.set_cache_limit(4 * 2**30)
    mx.random.seed(seed)
    guard = Pacer(run, lambda: boundary(run, auth), END, require_admission=True)
    guard()
    model = LanguageModel(ModelConfig(**RECIPE['model']))
    count = sum(v.size for _, v in tree_flatten(model.parameters()))
    need(count == RECIPE['parameters'], 'Unexpected decoder size')
    optimizer = optim.AdamW(
        learning_rate=RECIPE['peak'], betas=[0.9, 0.95], weight_decay=0.1, bias_correction=True
    )
    update = make_training_step(model, optimizer, compiled=True)
    mx.eval(model.parameters(), optimizer.state)
    write(
        folder / 'config.json',
        dict(
            **RECIPE,
            plan_sha256=auth['plan_sha256'],
            source_weights_by_sequence=train_data.weights,
            device=mx.device_info(),
        ),
    )
    shutil.copy2(DATA / 'tokenizer.json', folder / 'tokenizer.json')
    state = dict(
        step=0, tokens=0, source_tokens=Counter(), started_at=time.time(), signature=auth['plan_sha256']
    )
    saved = 0
    last_save = time.monotonic()
    start = last_save

    def emit(event, **fields):
        row = dict(
            event=event,
            step=state['step'],
            tokens=state['tokens'],
            elapsed=time.monotonic() - start,
            at=time.time(),
            **fields,
        )
        with (folder / 'metrics.jsonl').open('a') as log:
            log.write(json.dumps(row, allow_nan=False) + '\n')
        progress(run, PHASE, **row)

    def save():
        nonlocal saved, last_save
        if state['step'] > saved:
            tick(run, auth)
            need(optimizer.state['step'].item() == state['step'], 'Optimizer drift')
            path = checkpoint(folder, model, optimizer, train_data, state)
            saved = state['step']
            last_save = time.monotonic()
            emit('checkpoint', checkpoint=path.name)

    def check():
        boundary(run, auth)
        if guard.resting:
            save()

    guard.tick = check
    emit('start', parameters=count, resumed=False)
    try:
        emit('development', **development(model, run, guard))
        last_eval = time.monotonic()
        while True:
            guard()
            x, y, mask, _ = train_data.batch(RECIPE['batch_size'])
            lr = rate(state['step'], state['tokens'])
            with monitor.span('slm.train.main.step'):
                loss, norm = update(mx.array(x), mx.array(y), mx.array(mask), mx.array(lr))
                mx.eval(model.parameters(), optimizer.state, loss, norm)
                value, gradient = loss.item(), norm.item()
            need(math.isfinite(value) and math.isfinite(gradient), 'Nonfinite update')
            state['step'] += 1
            state['tokens'] += int(mask.sum())
            state['source_tokens'].update(train_data.last_batch_source_tokens)
            monitor.event(dict(event='train', step=state['step'], tokens=state['tokens'], loss=value, lr=lr))
            if state['step'] == 1 or state['step'] % 20 == 0:
                emit('train', loss=value, grad_norm=gradient, lr=lr, peak_bytes=mx.get_peak_memory())
            if state['step'] == 10 or time.monotonic() - last_save >= RECIPE['checkpoint_seconds']:
                save()
            if time.monotonic() - last_eval >= RECIPE['eval_seconds']:
                save()
                emit('development', **development(model, run, guard))
                last_eval = time.monotonic()
    except Cutoff:
        save()
    need(
        saved == state['step'] > 0 and sum(state['source_tokens'].values()) == state['tokens'],
        'No valid endpoint',
    )
    tick(run, auth)
    emit('finished', reason='cutoff')
    write(
        run / 'results.json',
        dict(**state, finished=time.time(), checkpoint=read(folder / 'latest.json')['checkpoint']),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', required=True)
    args = parser.parse_args()
    need(args.run == RUN and args.phase == PHASE, 'Invalid worker')
    auth = read(RUN / 'authorization.json')
    need(
        auth['parent'] == os.getppid() and auth['deadline'] == END and auth['explicit_start'] is True,
        'Bad authorization',
    )
    train(RUN, auth, globals()['_slm_perf'])


if __name__ == '__main__':
    main()
