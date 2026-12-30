"""Run the actual combined inference paths with the compact study batch boundaries."""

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
from .study_composition import RECIPE, adapter, weights
from .study_joint import parent
from .study_joint_eval import RECIPE as SERIAL
from .study_joint_speed import EVAL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['composition'], required=True)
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
    requests = read(EVAL / 'requests.json')
    coverage = read(run / 'plan.json')['coverage']
    tok = load_tokenizer(parent())
    config = ModelConfig(**parent().config)
    total = sum(map(len, requests.values())) * len(RECIPE['arms'])
    done = 0
    journals = {}
    size = RECIPE['max_batch']
    for arm in RECIPE['arms']:
        mode, configuration = arm.split('-')
        guard()
        folder = run / arm
        folder.mkdir(mode=0o700)
        path = weights(mode)
        need(sha(path) == coverage['modes'][mode], 'Changed backbone')
        mx.clear_cache()
        mx.reset_peak_memory()
        shared = restore(config, RECIPE['depth'], mode, path)
        short = (adapter('short'), coverage['adapters']['short'])
        choice = (adapter('choice'), coverage['adapters']['choice']) if configuration == 'both' else None
        model = compose(shared, short, choice)
        meta = {}
        for section, prompts in requests.items():
            journal = folder / (section + '.jsonl')
            with journal.open('x') as out:
                for i in range(0, len(prompts), size):
                    guard()
                    start = time.monotonic()
                    outputs = batch(model, tok, prompts[i : i + size], guard, limit=SERIAL[section])
                    row = dict(offset=i, seconds=time.monotonic() - start, outputs=outputs)
                    guard()
                    out.write(json.dumps(row, allow_nan=False) + '\n')
                    out.flush()
                    os.fsync(out.fileno())
                    done += len(outputs)
                    progress(run, 'composition', completed=done, total=total, section=section, arm=arm)
            meta[section] = dict(count=len(prompts), sha256=sha(journal))
        meta['peak_mib'] = round(mx.get_peak_memory() / 2**20, 2)
        journals[arm] = meta
        write(run / 'journals.json', journals)
        del model, shared
    need(done == total, 'Incomplete pass')
    guard()


if __name__ == '__main__':
    main()
