"""Generate without alternatives, then run a separate forced-assignment diagnostic."""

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

from .align_worker import greedy_generate
from .select_worker import score_batch
from .study_grounding_eval import MODELS, RECIPE, TRAIN, files, score_inputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['grounding_eval'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    tick(run, auth)
    need(globals()['_slm_perf'].mode == 'light', 'Monitoring required')
    import mlx.core as mx

    from slm.model import LanguageModel, ModelConfig

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    prompts = read(run / 'generation.json')
    coverage = read(run / 'plan.json')['coverage']
    totals = len(MODELS) * (coverage['questions'] + coverage['pairs']) + 2 * coverage['breadth']
    done = 0
    journals = {}
    for arm in MODELS:
        tick(run, auth)
        f = files(arm)
        need(sha(f.weights) == coverage['weights'][arm], 'Weights changed')
        tok = load_tokenizer(f)
        model = LanguageModel(ModelConfig(**f.config))
        model.load_weights(str(f.weights))
        model.eval()
        mx.eval(model.parameters())
        tasks = ['free', 'assignment'] if arm == 'original' else ['free', 'breadth', 'assignment']
        for task in tasks:
            name = arm + '-' + task
            path = run / (name + '.jsonl')
            start = time.monotonic()
            requests = read(TRAIN / 'pairs.json') if task == 'assignment' else prompts[task]
            with path.open('x') as out:
                for i, item in enumerate(requests):
                    tick(run, auth)
                    wall, mono = time.time(), time.monotonic()
                    if task == 'assignment':
                        examples = score_inputs(tok, item)
                        result = dict(
                            scores=score_batch(model, examples), lengths=[len(y) for _, y in examples]
                        )
                    else:
                        result = greedy_generate(
                            model,
                            tok,
                            item,
                            RECIPE[task],
                            min(auth['deadline'], wall + RECIPE['task_seconds']),
                        )
                        need(result['token_budget'] == RECIPE[task], 'Shortened output budget')
                    tick(run, auth)
                    elapsed = time.monotonic() - mono
                    need(max(elapsed, time.time() - wall) < RECIPE['task_seconds'], 'Task deadline')
                    out.write(json.dumps(dict(index=i, seconds=elapsed, **result), allow_nan=False) + '\n')
                    done += 1
                    if (i + 1) % 10 == 0 or i + 1 == len(requests):
                        out.flush()
                        os.fsync(out.fileno())
                        progress(run, 'grounding_eval', completed=done, total=totals, section=name)
            journals[name] = dict(sha256=sha(path), seconds=time.monotonic() - start, count=len(requests))
            write(run / 'journals.json', journals)
    need(done == totals, 'Incomplete pass')
    tick(run, auth)


if __name__ == '__main__':
    main()
