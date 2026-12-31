"""Common CPU runner for paired pooling and strength experiments."""

import argparse
import gc
import hashlib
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

from . import field_weights as fw
from .cpu_reserve import Guard
from .joint_worker import make_step
from .learning_worker import train_events
from .long_worker import model_for
from .scale_worker import compare


def train(study, net, cache, folder, rows, monitor, guard, notify):
    import mlx.core as mx
    import mlx.optimizers as optim

    from .prompt_readout import loss

    seed, _, _, double = study.spec(folder.name)
    mx.random.seed(seed)
    layer = fw.selector(double)
    opt = optim.AdamW(
        learning_rate=study.RECIPE['peak'], betas=[0.9, 0.95], weight_decay=0.01, bias_correction=True
    )
    opt.init(layer.trainable_parameters())
    mx.eval(layer.parameters(), opt.state)
    initial = hashlib.sha256(
        np.array(layer.left).tobytes() + np.array(layer.right).tobytes() + np.array(layer.gate).tobytes()
    ).hexdigest()
    step = make_step(layer, opt, lambda head, *args: loss(head, net.embedding, *args))
    log = folder / 'steps.jsonl'
    packed, features = cache
    tokens = targets = 0
    start = time.monotonic()
    with log.open('x') as out:
        for i, (frame, idx) in enumerate(study.batches.schedule(rows, seed, False), 1):
            guard()
            slots = np.array(idx, dtype=np.int32) + frame * study.data.SIZE
            with monitor.span('slm.train.main.step'):
                index = mx.array(slots)
                value, norm = step(mx.array(study.rate(i)), *(a[index] for a in features))
                mx.eval(value, norm, layer.parameters(), opt.state)
            tokens += int(np.count_nonzero(packed[1][slots]) + np.count_nonzero(packed[-1][slots]))
            targets += int(np.count_nonzero(packed[-1][slots]))
            need(math.isfinite(value.item()) and math.isfinite(norm.item()), 'Invalid update')
            row = dict(
                step=i,
                frame=frame,
                indices=idx,
                lr=study.rate(i),
                tokens=tokens,
                targets=targets,
                seconds=time.monotonic() - start,
                loss=value.item(),
                norm=norm.item(),
            )
            out.write(json.dumps(row, allow_nan=False) + '\n')
            if i == 1 or i % 20 == 0 or i == study.RECIPE['updates']:
                out.flush()
                os.fsync(out.fileno())
            notify(row)
    elapsed = time.monotonic() - start
    need(opt.state['step'].item() == study.RECIPE['updates'], 'Update mismatch')
    guard()
    path = folder / 'adapter.safetensors'
    layer.save_weights(str(path))
    return dict(
        train_seconds=elapsed,
        steps=sha(log),
        weights=sha(path),
        peak_mib=round(mx.get_peak_memory() / 2**20, 2),
        init=initial,
        adapter_bytes=path.stat().st_size,
    )


def assess(study, net, tables, layers, tok, questions, run, guard):
    import mlx.core as mx

    stops = {tok.token_to_id(t) for t in ('<eos>', '<bos>', '<pad>', '<question>')}
    path = run / 'answers.jsonl'
    with path.open('x') as out:
        for i in range(0, len(questions), 8):
            guard()
            requests = questions[i : i + 8]
            prompts = [study.prompt(tok, r.text()) for r in requests]
            fields = {key: fw.encode(net, tok, requests, v) for key, v in tables.items()}
            mx.eval(*fields.values())
            heads = {
                name: (lambda z, layer=layer, x=fields[study.key(name)]: layer(z, x))
                for name, layer in layers.items()
            }
            row = compare(net, heads, prompts, guard, stops, i // 8)
            out.write(json.dumps(row, allow_nan=False) + '\n')
            out.flush()
            os.fsync(out.fileno())
            progress(run, study.PHASE, stage='probe', completed=i + 8, total=len(questions))
    return sha(path)


def run_study(study, monitor):
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=[study.PHASE], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    need(
        run == study.RUN
        and monitor.mode == 'light'
        and auth['budget_seconds'] == study.RECIPE['seconds']
        and auth['deadline'] <= study.END,
        'Invalid paired author plan',
    )
    need(
        all(
            os.environ.get(k) == '1'
            for k in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')
        ),
        'Single-thread math required',
    )
    guard = Guard(run, lambda: tick(run, auth), study.END)
    guard()
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    need(mx.default_device() == mx.cpu, 'CPU required')
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)

    from .prompt_readout import cache

    tok = load_tokenizer(study.parent())
    rows = read(study.COHORT)
    tables = {None: None}
    questions = [
        q
        for fold in 'ab'
        for form in study.data.FORMS
        for q, _, _ in study.data.cases(study.half(rows, fold), form)
    ]
    need(len(questions) == 1152, 'Wrong probe inventory')
    net = model_for(12).backbone
    net.eval()
    net.freeze()
    caches, setup, fits = {}, {}, {}
    for fold in 'ab':
        guard()
        start = time.monotonic()
        packed, requests = study.data.layout(tok, study.half(rows, fold))
        states, _, labels, weights = cache(net, packed, guard)
        counts = study.counts(tok, study.half(rows, fold))
        path = run / (fold + '.npy')
        with path.open('xb') as f:
            np.save(f, counts, allow_pickle=False)
        tables[fold] = mx.array(fw.idf(counts, 96))
        for key in (None, fold):
            fields = mx.concatenate(
                [fw.encode(net, tok, requests[k : k + 8], tables[key]) for k in range(0, len(requests), 8)]
            )
            arrays = states, fields, labels, weights
            mx.eval(*arrays)
            caches[fold, key] = (packed, arrays)
        setup[fold] = dict(
            seconds=time.monotonic() - start,
            bytes=sum(a.nbytes for a in arrays) + fields.nbytes,
            frequencies=sha(path),
        )
    layers = {}
    elapsed = 0.0
    for index, name in enumerate(study.ARMS):
        guard()
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        _, fold, _, double = study.spec(name)
        folder = run / name
        folder.mkdir(mode=0o700)
        notify = train_events(
            run, study.PHASE, name, monitor, study.TOTAL, index * study.RECIPE['updates'], elapsed
        )
        fit = train(
            study, net, caches[fold, study.key(name)], folder, study.half(rows, fold), monitor, guard, notify
        )
        elapsed += fit['train_seconds']
        guard()
        layer = fw.selector(double)
        layer.load_weights(str(folder / 'adapter.safetensors'))
        layer.eval()
        mx.eval(layer.parameters())
        layers[name] = layer
        markers = fw.encode(net, tok, questions[:2])[:, 0]
        fit['gates'] = layer.weights(markers).tolist()
        fits[name] = fit
        write(run / 'results.json', dict(fits=fits, setup=setup))
        del layer
    responses = assess(study, net, tables, layers, tok, questions, run, guard)
    guard()
    write(
        run / 'results.json',
        dict(
            fits=fits, setup=setup, responses=responses, device='cpu', power_digest=sha(run / 'battery.jsonl')
        ),
    )
