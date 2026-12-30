"""Compare scheduling policies with the same model, requests, and window boundaries."""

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
from .packed import WINDOW, packed
from .study_joint import parent
from .study_joint_eval import RECIPE as SERIAL
from .study_joint_eval import WEIGHTS
from .study_joint_speed import EVAL
from .study_packed import RECIPE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['packed'], required=True)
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
    files = parent()
    tok = load_tokenizer(files)
    need(sha(WEIGHTS) == coverage['weights'], 'Weights changed')
    model = JointModel(ModelConfig(**files.config), RECIPE['depth'])
    model.load_weights(str(WEIGHTS))
    model.eval()
    mx.eval(model.parameters())
    total = sum(map(len, requests.values())) * len(RECIPE['order'])
    done = 0
    journals = {}
    for i, arm in enumerate(RECIPE['order']):
        for section, prompts in requests.items():
            name = f'{i}-{section}'
            path = run / (name + '.jsonl')
            limit = SERIAL[section]
            with path.open('x') as out:
                for offset in range(0, len(prompts), WINDOW):
                    guard()
                    window = prompts[offset : offset + WINDOW]
                    begin = time.monotonic()
                    if arm == 'arrival':
                        answers = []
                        for pos in range(0, len(window), 8):
                            answers.extend(batch(model, tok, window[pos : pos + 8], guard, limit))
                    else:
                        answers = packed(model, tok, window, guard, limit, release=arm == 'release')
                    row = dict(offset=offset, schedule=arm, seconds=time.monotonic() - begin, outputs=answers)
                    guard()
                    out.write(json.dumps(row, allow_nan=False) + '\n')
                    out.flush()
                    os.fsync(out.fileno())
                    done += len(answers)
                    progress(run, 'packed', completed=done, total=total, section=section, schedule=arm)
            journals[name] = sha(path)
            write(run / 'journals.json', journals)
    need(done == total, 'Incomplete pass')
    guard()


if __name__ == '__main__':
    main()
