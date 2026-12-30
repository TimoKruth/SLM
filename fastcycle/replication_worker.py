"""Request-only SLM replication using two weight files and the same user requests."""

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

from benchmark_eval.storage import sha, write
from screening.prepare import need
from screening.worker import progress, tick
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from .joint_inference import answer, method
from .option_inference import score_parent, select
from .replication_panel import SUFFIX, SUITE
from .study_joint import RECIPE as TRAINING
from .study_joint import parent
from .study_replication import RECIPE, WEIGHTS


def likelihood(model, tok, prompt):
    from .options import parse_options

    start = time.monotonic()
    p = parse_options(prompt)
    scores = score_parent(model.backbone, tok, prompt)
    value = p.answers[select(scores, len(p.answers), 'likelihood')]
    return dict(
        method='likelihood',
        scores=scores,
        generated=value,
        generated_tokens=len(tok.encode(value).ids),
        stop_reason='likelihood',
        seconds=time.monotonic() - start,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['replication'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    tick(run, auth)
    need(globals()['_slm_perf'].mode == 'light', 'Monitoring required')
    import mlx.core as mx

    from slm.model import LanguageModel, ModelConfig

    from .joint_model import JointModel

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    from .replication_reference import LOCK, verify_lock

    locked = verify_lock(sha(LOCK))
    need(
        locked['slm'] == auth['plan_sha256'] and locked['locked'] <= auth['start'], 'Participation not frozen'
    )
    requests = read(SUITE)
    coverage = read(run / 'plan.json')['coverage']
    tok = load_tokenizer(parent())
    total = len(requests) * len(RECIPE['arms'])
    done = 0
    journals = {}
    for arm in RECIPE['arms']:
        tick(run, auth)
        if arm in ('original', 'direct'):
            config = ModelConfig(**parent().config)
            if arm == 'original':
                need(sha(parent().weights) == coverage['original'], 'Parent drift')
                model = SimpleNamespace(backbone=LanguageModel(config))
                model.backbone.load_weights(str(parent().weights))
                model.backbone.eval()
                mx.eval(model.backbone.parameters())
            else:
                need(sha(WEIGHTS) == coverage['weights'], 'Joint drift')
                model = JointModel(config, TRAINING['depth'])
                model.load_weights(str(WEIGHTS))
                model.eval()
                mx.eval(model.parameters())
            saved = []
        path = run / (arm + '.jsonl')
        with path.open('x') as out:
            for i, request in enumerate(requests):
                tick(run, auth)
                question = request['prompt'].removesuffix(SUFFIX)
                start = time.monotonic()
                deadline = min(auth['deadline'], time.time() + RECIPE['task_seconds'])
                if arm in ('original', 'direct'):
                    row = answer(model, tok, question, RECIPE['output'], deadline, routed=False)
                    saved.append(row)
                elif arm == 'likelihood':
                    row = likelihood(model, tok, question) if method(tok, question) == 'option' else saved[i]
                elif method(tok, question) == 'causal':
                    row = saved[i]
                else:
                    row = answer(model, tok, question, RECIPE['output'], deadline)
                tick(run, auth)
                need(
                    time.monotonic() - start < RECIPE['task_seconds'] and time.time() < deadline,
                    'Task deadline',
                )
                out.write(json.dumps(dict(row, index=i), allow_nan=False) + '\n')
                done += 1
                if (i + 1) % 10 == 0 or i + 1 == len(requests):
                    out.flush()
                    os.fsync(out.fileno())
                    progress(run, 'replication', completed=done, total=total, section=arm)
        journals[arm] = dict(count=len(requests), sha256=sha(path))
        write(run / 'journals.json', journals)
    need(done == total, 'Incomplete pass')
    tick(run, auth)


if __name__ == '__main__':
    main()
