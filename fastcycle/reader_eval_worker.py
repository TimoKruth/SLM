"""Write blind reader endpoints. Unsupported questions keep their recorded parent response."""

import argparse
import json
import os
import time
from pathlib import Path

from benchmark_eval.storage import sha, write
from screening.prepare import need
from screening.worker import progress, tick
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from .reader_inference import predict, route
from .study_reader import parent
from .study_reader_eval import RECIPE, TRAIN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['reader_eval'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    tick(run, auth)
    need(globals()['_slm_perf'].mode == 'light', 'Monitoring required')
    import mlx.core as mx

    from slm.model import ModelConfig

    from .span_model import Reader

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    requests = read(run / 'requests.json')
    coverage = read(run / 'plan.json')['coverage']
    tok = load_tokenizer(parent())
    total = len(requests) * len(RECIPE['arms'])
    done = 0
    journals = {}
    for arm, depth in RECIPE['arms'].items():
        tick(run, auth)
        weights = TRAIN / arm / 'reader.safetensors'
        need(sha(weights) == coverage['weights'][arm], 'Weights changed')
        model = Reader(ModelConfig(**parent().config), depth)
        model.load_weights(str(weights))
        model.eval()
        mx.eval(model.parameters())
        path = run / (arm + '.jsonl')
        with path.open('x') as out:
            for i, question in enumerate(requests):
                tick(run, auth)
                wall, mono = time.time(), time.monotonic()
                result = predict(model, route(tok, question))
                tick(run, auth)
                elapsed = time.monotonic() - mono
                need(max(elapsed, time.time() - wall) < RECIPE['task_seconds'], 'Task deadline')
                out.write(json.dumps(dict(index=i, seconds=elapsed, **result), allow_nan=False) + '\n')
                done += 1
                if (i + 1) % 10 == 0 or i + 1 == len(requests):
                    out.flush()
                    os.fsync(out.fileno())
                    progress(run, 'reader_eval', completed=done, total=total, section=arm)
        journals[arm] = dict(count=len(requests), sha256=sha(path))
        write(run / 'journals.json', journals)
        del model
    need(done == total, 'Incomplete pass')
    tick(run, auth)


if __name__ == '__main__':
    main()
