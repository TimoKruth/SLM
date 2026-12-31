"""Compare frozen CPU decoding methods with no optimizer or graded task."""

import argparse
import gc
import json
import os
import time
from pathlib import Path

from benchmark_eval.storage import sha, write
from screening.prepare import need
from screening.worker import progress, tick
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import study_packing as study
from .cpu_reserve import Guard
from .long_worker import model_for


def main():
    monitor = globals()['_slm_perf']
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['packing'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    need(
        run == study.RUN
        and monitor.mode == 'light'
        and auth['budget_seconds'] == study.RECIPE['seconds']
        and auth['deadline'] <= study.END,
        'Invalid packing plan',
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
    from . import packed_prefix, shared_prefix
    from .author_head import encode_fields
    from .scale_head import ScaledSelector

    methods = dict(current=shared_prefix.branch, packed=packed_prefix.branch)
    net = model_for(12).backbone
    net.eval()
    net.freeze()
    tok = load_tokenizer(study.source.parent())
    stops = {tok.token_to_id(t) for t in ('<eos>', '<bos>', '<pad>', '<question>')}
    layers = {}
    for name in study.ARMS:
        guard()
        layer = ScaledSelector(study.source.spec(name)[2])
        layer.load_weights(str(study.weights(name)))
        layer.eval()
        mx.eval(layer.parameters())
        layers[name] = layer
    path = run / 'timing.jsonl'
    with path.open('x') as out:
        for j in range(13):
            guard()
            requests = study.requests(j)
            prompts = [study.prompt(tok, q.text()) for q in requests]
            fields = encode_fields(net, tok, requests)
            mx.eval(fields)
            heads = {name: (lambda z, layer=layer: layer(z, fields)) for name, layer in layers.items()}
            order = study.METHODS if j == 0 or j % 2 else study.METHODS[::-1]
            seconds, outputs, peaks = {}, {}, {}
            for k in order:
                guard()
                gc.collect()
                mx.clear_cache()
                mx.reset_peak_memory()
                with monitor.span('packing.' + k):
                    start = time.monotonic()
                    outputs[k] = methods[k](net, heads, prompts, 16, guard, stops)
                    seconds[k] = time.monotonic() - start
                peaks[k] = mx.get_peak_memory()
            record = dict(index=j, order=order, seconds=seconds, peak_bytes=peaks, outputs=outputs)
            out.write(json.dumps(record, allow_nan=False) + '\n')
            out.flush()
            os.fsync(out.fileno())
            need(outputs['current'] == outputs['packed'], 'Decoder mismatch')
            progress(run, 'packing', stage='comparison', completed=j + 1, total=13)
    guard()
    write(
        run / 'results.json', dict(device='cpu', power_digest=sha(run / 'battery.jsonl'), journal=sha(path))
    )


if __name__ == '__main__':
    main()
