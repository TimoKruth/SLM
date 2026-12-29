"""Blind worker. Only request text, weights and two training partitions are read for prediction."""

import argparse
import json
import os
import time
from pathlib import Path

from benchmark_eval.storage import sha, write
from screening.prepare import CHECKPOINT_SHA256, need
from screening.worker import progress, tick
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from .adapter import predict
from .evidence import SOURCES, Evidence, records
from .study_adapter import model_files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['adapter'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    tick(run, auth)
    need(globals()['_slm_perf'].mode == 'light', 'Monitoring required')
    import mlx.core as mx

    from slm.model import LanguageModel, ModelConfig

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    files = model_files()
    need(sha(files.weights) == CHECKPOINT_SHA256, 'Weights changed')
    tok = load_tokenizer(files)
    model = LanguageModel(ModelConfig(**files.config))
    model.load_weights(str(files.weights))
    model.eval()
    mx.eval(model.parameters())
    requests = read(run / 'requests.json')
    start = time.monotonic()
    evidence = Evidence(*(records(tok, s) for s in SOURCES))
    ready = time.monotonic()
    path = run / 'predictions.jsonl'

    def guard():
        tick(run, auth)
        need(time.monotonic() < cutoff and time.time() < wall, 'Question deadline')

    with path.open('x') as out:
        for i, request in enumerate(requests):
            cutoff, wall = time.monotonic() + 240, time.time() + 240
            result = predict(model, tok, request, evidence, guard)
            guard()
            out.write(json.dumps(dict(index=i, **result), allow_nan=False) + '\n')
            if (i + 1) % 10 == 0 or i + 1 in (52, len(requests)):
                out.flush()
                os.fsync(out.fileno())
                progress(run, 'adapter', completed=i + 1, total=len(requests))
            if i + 1 == 52:
                pilot = time.monotonic() - ready
    write(
        run / 'adapter.json',
        dict(
            journal=sha(path),
            weights=CHECKPOINT_SHA256,
            seconds=time.monotonic() - start,
            index_seconds=ready - start,
            pilot_seconds=pilot,
        ),
    )
    tick(run, auth)


if __name__ == '__main__':
    main()
