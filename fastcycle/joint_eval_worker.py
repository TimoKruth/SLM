"""Write direct and routed predictions before scoring either mode."""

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

from .joint_inference import answer, method
from .study_joint import parent
from .study_joint_eval import RECIPE, WEIGHTS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['joint_eval'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    tick(run, auth)
    need(globals()['_slm_perf'].mode == 'light', 'Monitoring required')
    import mlx.core as mx

    from slm.model import ModelConfig

    from .joint_model import JointModel

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    requests = read(run / 'requests.json')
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
    for section, prompts in requests.items():
        path = run / (section + '.jsonl')
        with path.open('x') as out:
            for i, question in enumerate(prompts):
                row = dict(index=i)
                for mode in ('direct', 'routed'):
                    tick(run, auth)
                    start = time.monotonic()
                    deadline = min(auth['deadline'], time.time() + RECIPE['task_seconds'])
                    if mode == 'routed' and method(tok, question) == 'causal':
                        row[mode] = row['direct']
                    else:
                        row[mode] = answer(
                            model, tok, question, RECIPE[section], deadline, routed=mode == 'routed'
                        )
                    tick(run, auth)
                    need(time.monotonic() - start < RECIPE['task_seconds'], 'Task deadline')
                out.write(json.dumps(row, allow_nan=False) + '\n')
                done += 1
                if (i + 1) % 10 == 0 or i + 1 == len(prompts):
                    out.flush()
                    os.fsync(out.fileno())
                    progress(run, 'joint_eval', completed=done, total=total, section=section)
        journals[section] = dict(count=len(prompts), sha256=sha(path))
        write(run / 'journals.json', journals)
    need(done == total, 'Incomplete pass')
    tick(run, auth)


if __name__ == '__main__':
    main()
