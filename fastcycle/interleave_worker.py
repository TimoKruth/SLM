"""Monitored paired fits with a shared frozen prefix and masked background targets."""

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

from . import interleave_data as data
from . import study_interleave as study
from .cache_worker import prefix, suffix_loss
from .clues_worker import model_for
from .decoding import decode
from .joint_worker import make_step
from .power_budget import Pacer


def fit(folder, packed, cache, guard, monitor, offset):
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
    mask = data.supervision(mask, kind == 'mixed')
    begin = time.monotonic()
    step = make_step(net, opt, suffix_loss)
    tokens = targets = 0
    log = folder / 'steps.jsonl'
    with log.open('x') as out:
        for i, indices in enumerate(data.schedule(seed), 1):
            guard()
            with monitor.span('slm.train.main.step'):
                x, y = ids[indices], mask[indices]
                args = data.base.targets(x, y, False)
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
            monitor.event(dict(step=offset + i, loss=row['loss']))
            if i == 1 or i % 32 == 0:
                out.flush()
                os.fsync(out.fileno())
                progress(
                    folder.parent,
                    study.PHASE,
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=[study.PHASE], required=True)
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
    tok = load_tokenizer(study.prior.parent())
    packed = data.pack(tok, read(run / 'training.json'))
    prompts = [data.base.prompt_ids(tok, p) for p in read(run / 'requests.json')]
    stops = {tok.token_to_id(t) for t in ('<eos>', '<bos>', '<pad>', '<question>', '<answer>')}
    journals, stats = {}, {}
    net = model_for()
    parts = []
    for i in range(0, len(packed[0]), 8):
        guard()
        h = prefix(net, mx.array(packed[0][i : i + 8, :-1]))
        mx.eval(h)
        parts.append(h)
        if i % 128 == 0:
            progress(run, study.PHASE, arm='parent', stage='cache', completed=i + 8, total=len(packed[0]))
    cache = mx.concatenate(parts, axis=0)
    mx.eval(cache)
    del parts
    for i, name in enumerate(['parent', *study.ARMS]):
        guard()
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        folder = run / name
        folder.mkdir(mode=0o700)
        stats[name] = {}
        if i:
            stats[name] = fit(folder, packed, cache, guard, monitor, (i - 1) * study.RECIPE['updates'])
            guard()
            net = model_for(study.ARMS[name][1])
            load(net, folder / 'adapter.safetensors')
            mx.eval(net.parameters())
        begin = time.monotonic()
        answers = []
        for j in range(0, len(prompts), 8):
            batch = decode(net, prompts[j : j + 8], study.RECIPE['limit'], guard, stops)
            answers.extend(dict(text=tok.decode(ids), tokens=len(ids)) for ids in batch)
            if j % 64 == 0 or len(answers) == len(prompts):
                progress(
                    run, study.PHASE, arm=name, stage='generation', completed=len(answers), total=len(prompts)
                )
        need(len(answers) == len(prompts), 'Incomplete generation')
        path = folder / 'answers.json'
        write(path, answers)
        journals[name] = sha(path)
        stats[name].update(
            prediction_seconds=time.monotonic() - begin, peak_mib=round(mx.get_peak_memory() / 2**20, 2)
        )
        del net
        write(run / 'cost.json', stats)
    guard()
    write(run / 'locked.json', dict(at=time.time(), plan=digest, journals=journals))
    results = study.score(run, plan, digest)
    guard()
    write(run / 'results.json', results)


if __name__ == '__main__':
    main()
