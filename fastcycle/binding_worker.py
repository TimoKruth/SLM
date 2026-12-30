"""Matched binding fits with cooperative power checks."""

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

from . import acquisition_data as data
from . import binding_data as batches
from . import study_binding as study
from .acquisition_worker import build_cache
from .cache_worker import suffix_loss
from .joint_worker import make_step
from .learning_worker import assess, train_events
from .long_worker import model_for
from .power_budget import Pacer, action, sample
from .recall_worker import adapter
from .study_joint import parent
from .study_recall import fact_dev


def train(folder, rows, packed, guard, monitor, notify):
    import mlx.core as mx
    import mlx.optimizers as optim

    from .low_rank import save

    seed, _, grouped, extra = study.spec(folder.name)
    model = adapter(seed)
    net = model.backbone
    net.train()
    opt = optim.AdamW(
        learning_rate=study.RECIPE['peak'], betas=[0.9, 0.95], weight_decay=0.01, bias_correction=True
    )
    opt.init(net.trainable_parameters())
    mx.eval(net.parameters(), opt.state)
    start = time.monotonic()
    cache = build_cache(net, packed[0], guard)
    build = time.monotonic() - start
    table = batches.branches(rows, packed)
    step = make_step(net, opt, batches.discriminative_loss if extra else suffix_loss)
    log = folder / 'steps.jsonl'
    tokens = targets = 0
    with log.open('x') as out:
        for i, (frame, indices) in enumerate(batches.schedule(rows, seed, grouped), 1):
            guard()
            with monitor.span('slm.train.main.step'):
                x, y = [a[frame, list(indices)] for a in packed]
                labels = batches.arguments(x, y, indices, table)
                if not extra:
                    labels = labels[:3]
                h = cache[mx.array(list(indices)) + frame * data.SIZE]
                loss, norm = step(mx.array(study.rate(i)), h, *map(mx.array, labels))
                mx.eval(loss, norm, net.trainable_parameters(), opt.state)
            tokens += int(np.count_nonzero(x[:, 1:]))
            targets += int(y.sum())
            need(math.isfinite(loss.item()) and math.isfinite(norm.item()), 'Nonfinite gradient')
            row = dict(
                step=i,
                frame=frame,
                indices=indices,
                loss=loss.item(),
                norm=norm.item(),
                lr=study.rate(i),
                tokens=tokens,
                targets=targets,
                seconds=time.monotonic() - start,
            )
            out.write(json.dumps(row, allow_nan=False) + '\n')
            if i == 1 or i % 20 == 0 or i == data.STEPS:
                out.flush()
                os.fsync(out.fileno())
            notify(row)
    elapsed = time.monotonic() - start
    need(opt.state['step'].item() == data.STEPS, 'Wrong update count')
    guard()
    path = folder / 'adapter.safetensors'
    save(net, path)
    return dict(
        weights=sha(path),
        steps=sha(log),
        train_seconds=elapsed,
        build_seconds=build,
        cache_bytes=cache.nbytes,
        peak_mib=round(mx.get_peak_memory() / 2**20, 2),
    )


def main():
    monitor = globals()['_slm_perf']
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['binding'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    need(
        monitor.mode == 'light' and auth['budget_seconds'] == study.RECIPE['seconds'],
        'Wrong monitoring or budget',
    )

    need(
        auth['deadline'] <= study.END and action(sample(time.time()), starting=True) == 'run',
        'Power or time changed',
    )
    guard = Pacer(run, lambda: tick(run, auth), study.END)

    guard()
    import mlx.core as mx

    from .low_rank import load

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    tok = load_tokenizer(parent())
    rows = read(study.FACTS)
    questions = study.questions(rows)
    dev = [t['prompt'] for t, _ in fact_dev()[1]]
    results = {}
    elapsed = 0.0

    def notice(name, stage):
        return lambda done, total: progress(
            run, 'binding', arm=name, stage=stage, completed=done, total=total
        )

    for index, name in enumerate(['start', *study.ARMS]):
        guard()
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        folder = run / name
        folder.mkdir(mode=0o700)
        if name == 'start':
            model = model_for(12)
            result = {}
        else:
            seed, fold, _, _ = study.spec(name)
            subset = study.half(rows, fold)
            packed = data.pack(tok, subset, False)
            events = train_events(
                run, 'binding', name, monitor, study.TOTAL, (index - 1) * data.STEPS, elapsed
            )
            result = train(folder, subset, packed, guard, monitor, events)
            elapsed += result['train_seconds']
            guard()
            model = adapter(seed)
            load(model.backbone, folder / 'adapter.safetensors')
        result['probe'] = assess(
            model, tok, questions, folder / 'probe.jsonl', guard, notice(name, 'probe'), 16
        )
        result['dev'] = assess(
            model, tok, dev, folder / 'development.jsonl', guard, notice(name, 'development')
        )
        results[name] = result
        write(run / 'results.json', dict(fits=results))
        del model
    guard()
    write(run / 'results.json', dict(fits=results, power_digest=sha(run / 'battery.jsonl')))


if __name__ == '__main__':
    main()
