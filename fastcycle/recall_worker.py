"""Learn a small fixed memory with equal exposure across three schedules."""

import gc
import json
import math
import os
import time

import numpy as np

from benchmark_eval.storage import sha, write
from screening.prepare import need
from screening.worker import progress
from slm.artifacts import load_tokenizer

from . import recall_data as data
from . import study_recall as study
from .align_worker import sparse_loss
from .joint_worker import arguments, make_step
from .learning_worker import assess, init, train_events
from .long_worker import model_for
from .study_joint import parent


def adapter(seed):
    import mlx.core as mx

    from .low_rank import attach

    mx.random.seed(seed)
    model = model_for(12)
    need(attach(model.backbone, 6, 16) == study.RECIPE['parameters'], 'Unexpected trainable parameters')
    return model


def train(folder, items, guard, monitor, notify):
    import mlx.core as mx
    import mlx.optimizers as optim

    from .low_rank import save

    kind, seed = study.spec(folder.name)
    model = adapter(seed)
    net = model.backbone
    net.train()
    opt = optim.AdamW(
        learning_rate=study.RECIPE['peak'], betas=[0.9, 0.95], weight_decay=0.01, bias_correction=True
    )
    opt.init(net.trainable_parameters())
    step = make_step(net, opt, sparse_loss)
    tokens = targets = 0
    elapsed = 0.0
    log = folder / 'steps.jsonl'
    with log.open('x') as out:
        for i, (x, y, indices, frame) in enumerate(data.batches(items, kind, seed), 1):
            guard()
            start = time.monotonic()
            with monitor.span('slm.train.main.step'):
                loss, norm = step(mx.array(study.rate(i)), *map(mx.array, arguments('language', x, y)))
                mx.eval(loss, norm, net.trainable_parameters(), opt.state)
            elapsed += time.monotonic() - start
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
                seconds=elapsed,
            )
            out.write(json.dumps(row, allow_nan=False) + '\n')
            if i == 1 or i % 20 == 0:
                out.flush()
                os.fsync(out.fileno())
            notify(row)
    need(opt.state['step'].item() == study.RECIPE['updates'], 'Bad update count')
    guard()
    path = folder / 'adapter.safetensors'
    save(net, path)
    return dict(
        weights=sha(path),
        steps=sha(log),
        train_seconds=elapsed,
        peak_mib=round(mx.get_peak_memory() / 2**20, 2),
    )


def main():
    monitor = globals()['_slm_perf']
    run, guard, _ = init('recall', study.RECIPE, monitor)
    import mlx.core as mx

    from .low_rank import load

    tok = load_tokenizer(parent())
    qs, answers = data.recover(tok)
    items = data.training_table(tok, qs, answers)
    dev = [t['prompt'] for t, _ in study.fact_dev()[1]]
    results = {}
    elapsed = 0.0

    def evaluating(name, stage):
        return lambda done, total: progress(run, 'recall', arm=name, stage=stage, completed=done, total=total)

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
            notify = train_events(run, 'recall', name, monitor, 5760, (index - 1) * 960, elapsed)
            result = train(folder, items, guard, monitor, notify)
            elapsed += result['train_seconds']
            guard()
            model = adapter(study.spec(name)[1])
            load(model.backbone, folder / 'adapter.safetensors')
            result['dev'] = assess(
                model, tok, dev, folder / 'development.jsonl', guard, evaluating(name, 'development')
            )
        result['probe'] = assess(
            model, tok, qs, folder / 'recall.jsonl', guard, evaluating(name, 'probe'), 16
        )
        results[name] = result
        write(run / 'results.json', results)
        del model
    guard()


if __name__ == '__main__':
    main()
