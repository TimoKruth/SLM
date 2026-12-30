"""Answer request strings only and seal every completed batch before advancing."""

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

from .compact import restore
from .joint_batch import batch
from .route_adapter import compose
from .study_blind import ARMS, RECIPE
from .study_composition import adapter, weights
from .study_joint import parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['blind'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')

    def guard():
        tick(run, auth)

    guard()
    need(globals()['_slm_perf'].mode == 'light', 'Monitoring required')
    import mlx.core as mx

    from slm.model import ModelConfig

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    prompts = read(run / 'requests.json')
    coverage = read(run / 'plan.json')['coverage']
    files = parent()
    tok = load_tokenizer(files)
    config = ModelConfig(**files.config)
    total = len(prompts) * len(ARMS)
    done = 0
    journals = {}
    size = RECIPE['max_batch']
    for arm in ARMS:
        mode, configuration = arm.split('-')
        guard()
        path = weights(mode)
        need(sha(path) == coverage['modes'][mode], 'Wrong model')
        mx.clear_cache()
        mx.reset_peak_memory()
        shared = restore(config, RECIPE['depth'], mode, path)
        short = (adapter('short'), coverage['adapters']['short'])
        choice = (adapter('choice'), coverage['adapters']['choice']) if configuration == 'both' else None
        model = shared if configuration == 'base' else compose(shared, short, choice)
        journal = run / (arm + '.jsonl')
        with journal.open('x') as out:
            for i in range(0, len(prompts), size):
                guard()
                start = time.monotonic()
                outputs = batch(model, tok, prompts[i : i + size], guard, limit=RECIPE['limit'])
                row = dict(offset=i, seconds=time.monotonic() - start, outputs=outputs)
                guard()
                out.write(json.dumps(row, allow_nan=False) + '\n')
                out.flush()
                os.fsync(out.fileno())
                done += len(outputs)
                progress(run, 'blind', completed=done, total=total, arm=arm)
        journals[arm] = dict(
            count=len(prompts), sha256=sha(journal), peak_mib=round(mx.get_peak_memory() / 2**20, 2)
        )
        write(run / 'journals.json', journals)
        del model, shared
    need(done == total, 'Incomplete pass')
    guard()


if __name__ == '__main__':
    main()
