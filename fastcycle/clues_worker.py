"""One power-paced 98M campaign. No adapter selection or partial grading."""

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from benchmark_eval.storage import read_plan, sha, write
from screening.prepare import need
from screening.worker import progress, tick
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import clues_data as data
from . import study_clues as study
from .cache_worker import prefix, suffix_loss
from .decoding import decode
from .joint_worker import make_step
from .power_budget import Pacer


def model_for(seed=None):
    import mlx.core as mx

    from slm.model import LanguageModel, ModelConfig

    from .low_rank import attach

    f = study.parent()
    net = LanguageModel(ModelConfig(**f.config))
    net.load_weights(str(f.weights), strict=True)
    if seed is not None:
        mx.random.seed(seed)
        need(attach(net) == study.RECIPE['parameters'], 'Wrong adapter')
    net.eval()
    mx.eval(net.parameters())
    return net


def fit(folder, rows, packed, guard, monitor, offset):
    import mlx.core as mx
    import mlx.optimizers as optim

    from .low_rank import save

    kind, seed = study.ARMS[folder.name]
    net = model_for(seed)
    net.train()
    opt = optim.AdamW(
        learning_rate=study.RECIPE['peak'], betas=[0.9, 0.95], weight_decay=0.01, bias_correction=True
    )
    opt.init(net.trainable_parameters())
    mx.eval(opt.state)
    ids, mask = packed
    begin = time.monotonic()
    hidden = []
    for i in range(0, len(ids), data.BATCH):
        guard()
        h = prefix(net, mx.array(ids[i : i + data.BATCH, :-1]))
        mx.eval(h)
        hidden.append(h)
    cache = mx.concatenate(hidden, axis=0)
    mx.eval(cache)
    step = make_step(net, opt, suffix_loss)
    tokens = targets = 0
    log = folder / 'steps.jsonl'
    with log.open('x') as out:
        for i, indices in enumerate(data.schedule(rows, kind, seed), 1):
            guard()
            with monitor.span('slm.train.main.step'):
                x, y = ids[indices], mask[indices]
                args = data.targets(x, y, kind == 'balance')
                loss, norm = step(mx.array(study.rate(i)), cache[mx.array(indices)], *map(mx.array, args))
                mx.eval(net.trainable_parameters(), opt.state, loss, norm)
            tokens += int(np.count_nonzero(x[:, 1:]))
            targets += int(y.sum())
            need(math.isfinite(loss.item()) and math.isfinite(norm.item()), 'Nonfinite update')
            row = dict(
                step=i,
                indices=indices,
                loss=loss.item(),
                norm=norm.item(),
                lr=study.rate(i),
                tokens=tokens,
                targets=targets,
            )
            out.write(json.dumps(row, allow_nan=False) + '\n')
            monitor.event(dict(step=offset + i, loss=row['loss'], elapsed=time.monotonic() - begin))
            if i == 1 or i % 32 == 0:
                out.flush()
                os.fsync(out.fileno())
                progress(
                    folder.parent,
                    'clues',
                    arm=folder.name,
                    stage='training',
                    completed=i,
                    total=study.RECIPE['updates'],
                )
    need(i == opt.state['step'].item() == study.RECIPE['updates'], 'Update count drift')
    guard()
    path = folder / 'adapter.safetensors'
    save(net, path)
    return dict(
        adapter=sha(path),
        journal=sha(log),
        tokens=tokens,
        targets=targets,
        updates=i,
        seconds=time.monotonic() - begin,
    )


def predict(net, tok, prompts, folder, guard):
    stops = {tok.token_to_id(t) for t in ('<eos>', '<bos>', '<pad>', '<question>', '<answer>')}
    begin = time.monotonic()
    answers = []
    for i in range(0, len(prompts), 8):
        batch = decode(net, prompts[i : i + 8], study.RECIPE['limit'], guard, stops)
        answers.extend(dict(text=tok.decode(ids), tokens=len(ids)) for ids in batch)
        if i % 64 == 0 or len(answers) == len(prompts):
            progress(
                folder.parent,
                'clues',
                arm=folder.name,
                stage='generation',
                completed=len(answers),
                total=len(prompts),
            )
    need(len(answers) == len(prompts), 'Incomplete generation')
    path = folder / 'answers.json'
    write(path, answers)
    return sha(path), time.monotonic() - begin


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['clues'], required=True)
    run = parser.parse_args().run
    monitor = globals()['_slm_perf']
    auth = read(run / 'authorization.json')
    digest = auth['plan_sha256']
    plan, _ = read_plan(run, digest)
    need(
        run == study.RUN
        and monitor.mode == 'light'
        and plan['recipe'] == study.RECIPE
        and auth['budget_seconds'] == study.RECIPE['seconds'],
        'Invalid launch',
    )
    guard = Pacer(run, lambda: tick(run, auth), auth['deadline'], require_admission=True)
    guard()
    import mlx.core as mx

    from .low_rank import load

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    tok = load_tokenizer(study.parent())
    rows = read(run / 'training.json')
    packed = data.pack(tok, rows)
    prompts = [data.prompt_ids(tok, p) for p in read(run / 'requests.json')]
    journals, stats = {}, {}
    for i, name in enumerate(['parent', *study.ARMS]):
        guard()
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        folder = run / name
        folder.mkdir(mode=0o700)
        if i:
            stats[name] = fit(folder, rows, packed, guard, monitor, (i - 1) * study.RECIPE['updates'])
            guard()
            net = model_for(study.ARMS[name][1])
            load(net, folder / 'adapter.safetensors')
            mx.eval(net.parameters())
        else:
            net = model_for()
            stats[name] = {}
        journals[name], stats[name]['prediction_seconds'] = predict(net, tok, prompts, folder, guard)
        stats[name]['peak_mib'] = round(mx.get_peak_memory() / 2**20, 2)
        del net
        write(run / 'cost.json', stats)
    guard()
    write(run / 'locked.json', dict(at=time.time(), plan=digest, journals=journals))
    results = study.score(run, plan, digest)
    guard()
    write(run / 'results.json', results)


if __name__ == '__main__':
    main()
