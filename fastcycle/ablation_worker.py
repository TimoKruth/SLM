"""Matched CE continuations, with independent rate and freezing interventions."""

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path

from benchmark_eval.storage import sha, write
from screening.prepare import need
from screening.worker import progress, tick
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from .joint_batch import batch
from .joint_worker import arguments, make_step
from .long_data import batches
from .long_worker import model_for
from .recovery import snapshot
from .study_ablation import ARMS, FROZEN, PROMPTS, RECIPE, TRAIN, rate, seed_for, trainable
from .study_depth import parent


def configure(model, freeze):
    from mlx.utils import tree_flatten

    if freeze:
        model.backbone.embedding.freeze()
        for block in model.backbone.blocks[: RECIPE['frozen_blocks']]:
            block.freeze()
    weights = dict(tree_flatten(model.trainable_parameters()))
    expected = {k for k, _ in tree_flatten(model.parameters()) if not (freeze and k.startswith(FROZEN))}
    need(weights.keys() == expected, 'Wrong trainable tensors')
    return sum(v.size for v in weights.values())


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
                    'ablation',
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

    seed = seed_for(label)
    mx.random.seed(seed)
    model = model_for(12)
    count = configure(model, label.startswith('frozen'))
    need(count == trainable(label), 'Wrong trainable count')
    model.train()
    opt = optim.AdamW(
        learning_rate=rate(label, 100), betas=[0.9, 0.95], weight_decay=0.1, bias_correction=True
    )
    opt.init(model.trainable_parameters())
    steps = {k: make_step(model, opt, fn) for k, fn in OBJECTIVES.items()}
    prompts = read(PROMPTS)
    folder = run / label
    folder.mkdir(mode=0o700)
    log = folder / 'steps.jsonl'
    result = dict(trainable=count)
    tokens = targets = 0
    seconds = 0.0
    updates = RECIPE['updates']
    digest = read(run / 'authorization.json')['plan_sha256']
    with log.open('x') as out:
        for i, (task, ids, labels, n, t) in enumerate(batches(TRAIN, seed, updates), 1):
            guard()
            start = time.monotonic()
            with monitor.span('slm.train.main.step'):
                loss, norm = steps[task](
                    mx.array(rate(label, i)), *map(mx.array, arguments(task, ids, labels))
                )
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
                lr=rate(label, i),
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
                    'ablation',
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['ablation'], required=True)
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


if __name__ == '__main__':
    main()
