"""One monitored training campaign, then a single blind pass per frozen endpoint."""

import argparse
import gc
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

from . import gap
from .depth_worker import expand
from .joint_batch import batch, chunks, pad
from .joint_worker import arguments, make_step
from .long_data import batches
from .options import encode_options, parse_options
from .recovery import snapshot
from .study_long import ARMS, EXTERNAL, RECIPE, TRAIN, parameters, parent, rate


def margin_loss(model, ids, labels):
    import mlx.core as mx
    import mlx.nn as nn

    target = labels[:, 0]
    scores = model.rank(ids, labels[:, 1:])
    ce = nn.losses.cross_entropy(scores, target, reduction='none')
    correct = mx.take_along_axis(scores, target[:, None], axis=1).squeeze(1)
    rival = mx.max(mx.where(mx.arange(scores.shape[1])[None, :] == target[:, None], -1e9, scores), axis=1)
    return mx.mean(ce + 0.25 * mx.maximum(0, 0.5 + rival - correct))


def model_for(layers, path=None):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from slm.model import ModelConfig

    from .joint_model import JointModel

    model = JointModel(ModelConfig(**parent().config), 4)
    if path is None:
        model.load_weights(str(gap.WEIGHTS))
        expand(model, layers)
    else:
        expand(model, layers)
        model.load_weights(str(path))
    mx.eval(model.parameters())
    count = sum(x.size for _, x in tree_flatten(model.parameters()))
    need(count == parameters(layers), 'Wrong parameter count')
    return model


def evaluate(model, tok, questions, folder, step, guard):
    path = folder / f'{step}.jsonl'
    model.eval()
    with path.open('x') as out:
        for i in range(0, len(questions), 8):
            guard()
            start = time.monotonic()
            responses = batch(model, tok, questions[i : i + 8], guard)
            out.write(
                json.dumps(
                    dict(offset=i, seconds=time.monotonic() - start, outputs=responses), allow_nan=False
                )
                + '\n'
            )
            out.flush()
            os.fsync(out.fileno())
            if i % 64 == 0:
                progress(
                    folder.parent,
                    'long197',
                    arm=folder.name,
                    update=step,
                    completed=i + len(responses),
                    total=len(questions),
                )
    model.train()
    return dict(count=len(questions), sha256=sha(path))


def fit(run, label, tok, monitor, guard, offset, elapsed):
    import mlx.core as mx
    import mlx.optimizers as optim

    from .joint_model import OBJECTIVES

    seed, layers = ARMS[label]
    mx.random.seed(seed)
    model = model_for(layers)
    model.train()
    opt = optim.AdamW(learning_rate=RECIPE['lr'], betas=[0.9, 0.95], weight_decay=0.1, bias_correction=True)
    opt.init(model.trainable_parameters())
    steps = {k: make_step(model, opt, fn) for k, fn in dict(OBJECTIVES, option=margin_loss).items()}
    prompts = read(run / 'development.json')
    folder = run / label
    folder.mkdir(mode=0o700)
    log = folder / 'steps.jsonl'
    result = dict(parameters=parameters(layers))
    tokens = targets = 0
    seconds = 0.0
    updates = RECIPE['updates']
    digest = read(run / 'authorization.json')['plan_sha256']
    with log.open('x') as out:
        for i, (task, ids, labels, n, t) in enumerate(batches(TRAIN, seed, updates), 1):
            guard()
            start = time.monotonic()
            with monitor.span('slm.train.main.step'):
                loss, norm = steps[task](mx.array(rate(i)), *map(mx.array, arguments(task, ids, labels)))
                mx.eval(loss, norm, model.parameters(), opt.state)
            seconds += time.monotonic() - start
            need(math.isfinite(loss.item()) and math.isfinite(norm.item()), 'Nonfinite gradient or loss')
            tokens += n
            targets += t
            row = dict(
                step=i,
                task=task,
                tokens=tokens,
                targets=targets,
                loss=loss.item(),
                norm=norm.item(),
                lr=rate(i),
                seconds=seconds,
            )
            out.write(json.dumps(row, allow_nan=False) + '\n')
            event = dict(step=offset + i, loss=row['loss'], elapsed=elapsed + seconds)
            monitor.event(event)
            if i == 1 or i % 20 == 0:
                out.flush()
                os.fsync(out.fileno())
                progress(
                    run,
                    'long197',
                    arm=label,
                    total=updates * len(ARMS),
                    tokens=tokens,
                    targets=targets,
                    **event,
                )
            if i % 600 == 0:
                guard()
                questions = prompts['questions']
                if i < updates:
                    snapshot(folder, model, opt, row, digest)
                    questions = [questions[j] for j in prompts['probe']]
                else:
                    path = folder / 'model.safetensors'
                    model.save_weights(str(path))
                    result['weights'] = sha(path)
                result[str(i)] = evaluate(model, tok, questions, folder, i, guard)
    need(opt.state['step'].item() == updates, 'Optimizer step drift')
    return dict(
        **result, train_seconds=seconds, steps=sha(log), peak_mib=round(mx.get_peak_memory() / 2**20, 2)
    )


def test_choices(model, tok, questions, guard, notify):
    import mlx.core as mx

    items = []
    for i, prompt in enumerate(questions):
        ex = encode_options(tok, parse_options(prompt))
        need(ex and len(ex.options) == 4, 'Invalid transfer prompt')
        for k, order in enumerate((range(4), range(3, -1, -1))):
            seq, ends = ex.ordered(order)
            items.append((i, seq, k, ends))
    scores = np.full((len(questions), 2, 4), np.nan, dtype=np.float32)
    count = 0
    for group in chunks(items, 16, 4096):
        guard()
        logits = model.rank(mx.array(pad([g[1] for g in group])), mx.array([g[3] for g in group]))
        for (i, _, order, _), values in zip(group, logits.tolist(), strict=True):
            scores[i, order] = values[:4]
        count += len(group)
        if count % 128 < len(group):
            notify(count)
    need(np.isfinite(scores).all(), 'Incomplete choice scores')
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['long197'], required=True)
    run = parser.parse_args().run
    monitor = globals()['_slm_perf']
    auth = read(run / 'authorization.json')
    need(
        monitor.mode == 'light' and auth['budget_seconds'] == RECIPE['seconds'], 'Invalid monitoring or time'
    )

    def guard():
        tick(run, auth)

    guard()
    import mlx.core as mx

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    tok = load_tokenizer(parent())
    results = {}
    elapsed = 0.0
    for index, label in enumerate(ARMS):
        guard()
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        result = fit(run, label, tok, monitor, guard, index * RECIPE['updates'], elapsed)
        results[label] = result
        elapsed += result['train_seconds']
        write(run / 'training.json', results)
    guard()
    lock = run / 'endpoints.json'
    write(
        lock,
        dict(
            training=sha(run / 'training.json'),
            plan=auth['plan_sha256'],
            base=gap.BASE,
            weights={k: v['weights'] for k, v in results.items()},
            locked=time.time(),
        ),
    )
    digest = sha(lock)
    questions = read(EXTERNAL / 'requests.json')
    meta = {}
    for label in ('start', *ARMS):
        guard()
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        path = gap.WEIGHTS if label == 'start' else run / label / 'model.safetensors'
        expected = gap.BASE if label == 'start' else results[label]['weights']
        need(sha(lock) == digest and sha(path) == expected, 'Endpoint drift')
        model = model_for(12 if label == 'start' else ARMS[label][1], path)
        model.eval()

        def notify(count):
            progress(run, 'long197', arm=label, update=0, completed=count, total=2 * len(questions))

        started = time.time()
        start = time.monotonic()
        scores = test_choices(model, tok, questions, guard, notify)
        seconds = time.monotonic() - start
        output = run / f'{label}.npy'
        np.save(output, scores, allow_pickle=False)
        meta[label] = dict(
            started=started,
            seconds=seconds,
            scores=sha(output),
            weights=expected,
            peak_mib=round(mx.get_peak_memory() / 2**20, 2),
        )
        write(run / 'external.json', dict(lock=digest, arms=meta))
        del model
    guard()


if __name__ == '__main__':
    main()
