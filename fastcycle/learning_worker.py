"""Supervised updates and endpoint-only evaluations with the lower eight layers frozen."""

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

from . import learning_data as data
from . import study_learning as study
from .ablation_worker import configure
from .joint_batch import batch
from .joint_worker import arguments, make_step
from .learning_batches import batches, table, unpack
from .long_worker import model_for
from .recovery import snapshot
from .study_joint import parent


def assess(model, tok, questions, path, guard, notify, limit=256):
    model.eval()
    with path.open('x') as out:
        for i in range(0, len(questions), 8):
            guard()
            start = time.monotonic()
            rows = batch(model, tok, questions[i : i + 8], guard, limit=limit)
            out.write(
                json.dumps(dict(offset=i, seconds=time.monotonic() - start, outputs=rows), allow_nan=False)
                + '\n'
            )
            if i % 64 == 0 or i + len(rows) == len(questions):
                out.flush()
                os.fsync(out.fileno())
                notify(i + len(rows), len(questions))
    return dict(count=len(questions), sha256=sha(path))


def difficulty(model, guard, notify):
    import mlx.core as mx

    from .joint_model import option_objective

    model.eval()
    scores = {}
    for seed in data.SEEDS:
        t = table('clean', seed)
        losses = []
        for i, task in enumerate(data.schedule(seed)):
            if task != 'option':
                continue
            guard()
            x, y = unpack(t, task, i)
            loss = option_objective(model, mx.array(x.astype('int32')), mx.array(y)).item()
            need(math.isfinite(loss) and loss >= 0, 'Invalid training difficulty')
            losses.append(loss)
            if len(losses) % 100 == 0:
                notify(str(seed), len(losses), 1600)
        scores[str(seed)] = losses
    return scores


def fit(folder, model, stream, peak, rate, checkpoint_every, guard, monitor, notify, plan):
    import mlx.core as mx
    import mlx.optimizers as optim

    from .joint_model import OBJECTIVES

    model.train()
    count = configure(model, True)
    need(count == study.prior.trainable('frozen'), 'Freeze mismatch')
    opt = optim.AdamW(learning_rate=peak, betas=[0.9, 0.95], weight_decay=0.1, bias_correction=True)
    opt.init(model.trainable_parameters())
    steps = {k: make_step(model, opt, fn) for k, fn in OBJECTIVES.items()}
    folder.mkdir(mode=0o700)
    log = folder / 'steps.jsonl'
    tokens = targets = 0
    seconds = 0.0
    with log.open('x') as out:
        for i, (task, ids, labels, n, t, slot) in enumerate(stream, 1):
            guard()
            obj = 'language' if task == 'fact' else task
            start = time.monotonic()
            with monitor.span('slm.train.main.step'):
                loss, norm = steps[obj](mx.array(rate(i)), *map(mx.array, arguments(obj, ids, labels)))
                mx.eval(loss, norm, model.parameters(), opt.state)
            seconds += time.monotonic() - start
            need(math.isfinite(loss.item()) and math.isfinite(norm.item()), 'Nonfinite update')
            tokens += n
            targets += t
            row = dict(
                step=i,
                batch=slot,
                task=task,
                tokens=tokens,
                targets=targets,
                loss=loss.item(),
                norm=norm.item(),
                lr=rate(i),
                seconds=seconds,
            )
            out.write(json.dumps(row, allow_nan=False) + '\n')
            if i == 1 or i % 20 == 0:
                out.flush()
                os.fsync(out.fileno())
            notify(row)
            if checkpoint_every and i % checkpoint_every == 0:
                guard()
                snapshot(folder, model, opt, row, plan)
    need(opt.state['step'].item() == i, 'Update count drift')
    guard()
    path = folder / 'model.safetensors'
    model.save_weights(str(path))
    return dict(
        weights=sha(path),
        trainable=count,
        steps=sha(log),
        train_seconds=seconds,
        peak_mib=round(mx.get_peak_memory() / 2**20, 2),
    )


def init(phase, recipe, monitor):
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=[phase], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    need(
        monitor.mode == 'light'
        and auth['budget_seconds'] == recipe['seconds']
        and auth['deadline'] <= study.END,
        'Invalid monitoring or time',
    )

    def guard():
        tick(run, auth)

    guard()
    import mlx.core as mx

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    return run, guard, auth['plan_sha256']


def train_events(run, phase, arm, monitor, total, offset, elapsed):
    def notify(row):
        i = row['step']
        event = dict(step=offset + i, loss=row['loss'], elapsed=elapsed + row['seconds'])
        monitor.event(event)
        if i == 1 or i % 20 == 0:
            progress(run, phase, arm=arm, total=total, tokens=row['tokens'], targets=row['targets'], **event)

    return notify


def main():
    monitor = globals()['_slm_perf']
    run, guard, plan = init('learning', study.RECIPE, monitor)
    import mlx.core as mx

    tok = load_tokenizer(parent())
    model = model_for(12)
    questions = read(study.QUESTIONS)
    dev = read(study.prior.PROMPTS)['questions']

    def evaluating(name, stage):
        return lambda done, total: progress(
            run, 'learning', arm=name, stage=stage, completed=done, total=total
        )

    base = assess(model, tok, questions, run / 'recall.jsonl', guard, evaluating('start', 'recall'), 16)
    scores = difficulty(model, guard, lambda seed, n, total: evaluating(seed, 'difficulty')(n, total))
    write(run / 'difficulty.json', scores)
    del model
    results = dict(start=base, difficulty=sha(run / 'difficulty.json'), fits={})
    elapsed = 0.0
    for index, name in enumerate(study.ARMS):
        guard()
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        seed = data.SEEDS[int(name[-1]) - 1]
        mx.random.seed(seed)
        model = model_for(12)
        folder = run / name
        notify = train_events(
            run, 'learning', name, monitor, data.UPDATES * len(study.ARMS), index * data.UPDATES, elapsed
        )
        item = fit(
            folder,
            model,
            batches(name, scores[str(seed)]),
            study.RECIPE['peak'],
            study.rate,
            800,
            guard,
            monitor,
            notify,
            plan,
        )
        elapsed += item['train_seconds']
        item['dev'] = assess(
            model, tok, dev, folder / 'development.jsonl', guard, evaluating(name, 'development')
        )
        item['recall'] = assess(
            model, tok, questions, folder / 'recall.jsonl', guard, evaluating(name, 'recall'), 16
        )
        results['fits'][name] = item
        write(run / 'results.json', results)
        del model
    guard()


if __name__ == '__main__':
    main()
