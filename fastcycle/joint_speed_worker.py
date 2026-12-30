"""Time bounded batches against the same questions as the earlier serial run."""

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

from .joint_batch import batch
from .study_joint import parent
from .study_joint_eval import RECIPE as SERIAL
from .study_joint_eval import WEIGHTS
from .study_joint_speed import EVAL, RECIPE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['joint_speed'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')

    def guard():
        tick(run, auth)

    guard()
    need(globals()['_slm_perf'].mode == 'light', 'Monitoring required')
    import mlx.core as mx

    from slm.model import ModelConfig

    from .joint_model import JointModel

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    requests = read(EVAL / 'requests.json')
    coverage = read(run / 'plan.json')['coverage']
    tok = load_tokenizer(parent())
    need(sha(WEIGHTS) == coverage['weights'], 'Weights changed')
    model = JointModel(ModelConfig(**parent().config), RECIPE['depth'])
    model.load_weights(str(WEIGHTS))
    model.eval()
    mx.eval(model.parameters())
    total = sum(map(len, requests.values()))
    done = 0
    journals = {}
    size = RECIPE['max_batch']
    for section, prompts in requests.items():
        path = run / (section + '.jsonl')
        with path.open('x') as out:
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
                progress(run, 'joint_speed', completed=done, total=total, section=section)
        journals[section] = dict(count=len(prompts), sha256=sha(path))
        write(run / 'journals.json', journals)
    need(done == total, 'Incomplete pass')
    guard()


if __name__ == '__main__':
    main()
