"""One CPU-only experiment with balanced swaps of paired questions."""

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

from . import study_authors as study
from .cpu_reserve import Guard
from .joint_worker import make_step
from .learning_worker import train_events
from .long_worker import model_for


def train(net, cache, folder, rows, monitor, guard, notify):
    import mlx.core as mx
    import mlx.optimizers as optim

    from .author_head import Selector
    from .prompt_readout import loss

    seed, _, learned = study.spec(folder.name)
    mx.random.seed(seed)
    layer = Selector(learned)
    opt = optim.AdamW(
        learning_rate=study.RECIPE['peak'], betas=[0.9, 0.95], weight_decay=0.01, bias_correction=True
    )
    opt.init(layer.trainable_parameters())
    mx.eval(layer.parameters(), opt.state)
    initial = hashlib.sha256(np.array(layer.left).tobytes() + np.array(layer.right).tobytes()).hexdigest()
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


def assess(net, layer, tok, questions, folder, guard, stage, limit):
    from .author_head import generate

    stops = {tok.token_to_id(t) for t in ('<eos>', '<bos>', '<pad>', '<question>')}
    path = folder / (stage + '.jsonl')
    with path.open('x') as out:
        for i in range(0, len(questions), 8):
            guard()
            start = time.monotonic()
            requests = questions[i : i + 8]
            prompts = [study.previous.prompt(tok, r.text()) for r in requests]
            seqs = generate(net, tok, layer, requests, prompts, guard, stops)
            rows = [
                dict(method='causal', text=tok.decode(seq), tokens=len(seq), limited=len(seq) == limit)
                for seq in seqs
            ]
            out.write(
                json.dumps(dict(offset=i, seconds=time.monotonic() - start, outputs=rows), allow_nan=False)
                + '\n'
            )
            if i % 64 == 0 or i + len(rows) == len(questions):
                out.flush()
                os.fsync(out.fileno())
                progress(
                    folder.parent,
                    'authors',
                    arm=folder.name,
                    stage=stage,
                    completed=i + len(rows),
                    total=len(questions),
                )
    return dict(count=len(questions), sha256=sha(path))


def main():
    monitor = globals()['_slm_perf']
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['authors'], required=True)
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
    from .author_head import Selector, encode_fields
    from .prompt_readout import cache

    tok = load_tokenizer(study.parent())
    rows = read(run / 'cohort.json')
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
    elapsed = 0.0
    for index, name in enumerate(study.ARMS):
        guard()
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        _, fold, learned = study.spec(name)
        folder = run / name
        folder.mkdir(mode=0o700)
        notify = train_events(
            run, 'authors', name, monitor, study.TOTAL, index * study.RECIPE['updates'], elapsed
        )
        fit = train(net, caches[fold], folder, study.half(rows, fold), monitor, guard, notify)
        elapsed += fit['train_seconds']
        guard()
        layer = Selector(learned)
        layer.load_weights(str(folder / 'adapter.safetensors'))
        layer.eval()
        mx.eval(layer.parameters())
        fit['probe'] = assess(net, layer, tok, questions, folder, guard, 'probe', 16)
        markers = encode_fields(net, tok, questions[:2])[:, 0]
        fit['gates'] = layer.weights(markers).tolist()
        fits[name] = fit
        write(run / 'results.json', dict(fits=fits, setup=setup))
        del layer
    guard()
    write(
        run / 'results.json',
        dict(fits=fits, setup=setup, device='cpu', power_digest=sha(run / 'battery.jsonl')),
    )


if __name__ == '__main__':
    main()
