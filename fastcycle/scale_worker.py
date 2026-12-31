"""Compare selector stability across seeds and validate shared-prefix decoding."""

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

from . import study_scale as study
from .cpu_reserve import Guard
from .joint_worker import make_step
from .learning_worker import train_events
from .long_worker import model_for


def train(net, cache, folder, rows, monitor, guard, notify):
    import mlx.core as mx
    import mlx.optimizers as optim

    from .prompt_readout import loss
    from .scale_head import ScaledSelector

    seed, _, scaled = study.spec(folder.name)
    mx.random.seed(seed)
    layer = ScaledSelector(scaled)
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


def direct(net, heads, prompts, steps, guard, stops):
    from types import SimpleNamespace

    from .decoding import decode

    results = {}
    for name, head in heads.items():
        proxy = SimpleNamespace(
            config=net.config,
            embedding=net.embedding,
            blocks=net.blocks,
            norm=lambda h, fn=head: fn(net.norm(h)),
        )
        results[name] = decode(proxy, prompts, steps, guard, stops)
    return results


def compare(net, heads, prompts, guard, stops, j):
    from .shared_prefix import branch

    record = dict(offset=j * 8)
    methods = [(branch, 'shared', 'ids')]
    if j % 12 == 0:
        record['direct_first'] = j % 24 == 0
        methods.insert(0 if record['direct_first'] else 1, (direct, 'direct', 'reference'))
    for fn, timing, output in methods:
        guard()
        start = time.monotonic()
        record[output] = fn(net, heads, prompts, 16, guard, stops)
        record[timing] = time.monotonic() - start
    if 'reference' in record:
        need(record['reference'] == record['ids'], 'Diverging token sequences')
    return record


def assess(net, layers, tok, questions, run, guard):
    import mlx.core as mx

    from .author_head import encode_fields

    stops = {tok.token_to_id(t) for t in ('<eos>', '<bos>', '<pad>', '<question>')}
    path = run / 'answers.jsonl'
    with path.open('x') as out:
        for i in range(0, len(questions), 8):
            guard()
            requests = questions[i : i + 8]
            prompts = [study.prior.previous.prompt(tok, r.text()) for r in requests]
            fields = encode_fields(net, tok, requests)
            mx.eval(fields)
            heads = {name: (lambda z, layer=layer: layer(z, fields)) for name, layer in layers.items()}
            row = compare(net, heads, prompts, guard, stops, i // 8)
            out.write(json.dumps(row, allow_nan=False) + '\n')
            out.flush()
            os.fsync(out.fileno())
            progress(run, 'scale', stage='probe', completed=i + 8, total=len(questions))
    return sha(path)


def main():
    monitor = globals()['_slm_perf']
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['scale'], required=True)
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
    from .author_head import encode_fields
    from .prompt_readout import cache
    from .scale_head import ScaledSelector

    tok = load_tokenizer(study.parent())
    rows = read(study.COHORT)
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
        fields = mx.concatenate(
            [encode_fields(net, tok, requests[k : k + 8]) for k in range(0, len(requests), 8)]
        )
        arrays = states, fields, labels, weights
        mx.eval(*arrays)
        caches[fold] = (packed, arrays)
        setup[fold] = dict(seconds=time.monotonic() - start, bytes=sum(a.nbytes for a in arrays))
    layers = {}
    elapsed = 0.0
    for index, name in enumerate(study.ARMS):
        guard()
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        _, fold, scaled = study.spec(name)
        folder = run / name
        folder.mkdir(mode=0o700)
        notify = train_events(
            run, 'scale', name, monitor, study.TOTAL, index * study.RECIPE['updates'], elapsed
        )
        fit = train(net, caches[fold], folder, study.half(rows, fold), monitor, guard, notify)
        elapsed += fit['train_seconds']
        guard()
        layer = ScaledSelector(scaled)
        layer.load_weights(str(folder / 'adapter.safetensors'))
        layer.eval()
        mx.eval(layer.parameters())
        layers[name] = layer
        markers = encode_fields(net, tok, questions[:2])[:, 0]
        fit['gates'] = layer.weights(markers).tolist()
        fits[name] = fit
        write(run / 'results.json', dict(fits=fits, setup=setup))
        del layer
    responses = assess(net, layers, tok, questions, run, guard)
    guard()
    write(
        run / 'results.json',
        dict(
            fits=fits, setup=setup, responses=responses, device='cpu', power_digest=sha(run / 'battery.jsonl')
        ),
    )


if __name__ == '__main__':
    main()
