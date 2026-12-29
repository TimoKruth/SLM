"""Question-only prediction. Record generation cutoffs before rendering assisted answers."""

import argparse
import json
import os
import time
from pathlib import Path

from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import load_tasks
from screening.prepare import need
from screening.worker import progress, tick
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from .adapter import displayed, final, predict, split_request, support
from .decoding import decode
from .evidence import SOURCES, Evidence, records
from .study_exam import ARMS, RECIPE, SUITE, candidate, contract, parent


def answer(model, tok, prompt, evidence, guard):
    question, rule = (prompt, None) if evidence is None else split_request(contract(prompt))
    if rule and displayed(question):
        result = predict(model, tok, contract(prompt), evidence, guard)
        need(result['method'] == 'choice', 'Expected ranking')
        return dict(text=result['answer'], method='choice', tokens=0, cutoff=False)
    ids = tok.encode('<bos><question>\n' + question + '\n<answer>\n').ids
    stops = {tok.token_to_id(t) for t in ('<eos>', '<bos>', '<pad>', '<question>')}
    output = decode(model, [ids], RECIPE['output'], guard, stops)[0]
    extra = support(question, evidence) if rule else None
    text = final(extra[1] if extra else tok.decode(output), rule)
    return dict(
        text=text,
        method=extra[0] if extra else 'greedy',
        tokens=len(output),
        cutoff=len(output) == RECIPE['output'],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['challenge'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    tick(run, auth)
    need(globals()['_slm_perf'].mode == 'light', 'Monitoring required')
    import mlx.core as mx

    from slm.model import LanguageModel, ModelConfig

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    tok = load_tokenizer(parent())
    prompts = [t['prompt'] for t in load_tasks(SUITE)]
    summaries = {}
    for arm in [*ARMS, 'diagnostic']:
        tick(run, auth)
        if arm in ('original', 'candidate'):
            f = parent() if arm == 'original' else candidate()
            need(sha(f.weights) == RECIPE[arm], 'Changed weights')
            model = LanguageModel(ModelConfig(**f.config))
            model.load_weights(str(f.weights))
            model.eval()
            mx.eval(model.parameters())
        evidence = Evidence(*(records(tok, s) for s in SOURCES)) if arm == 'assisted' else None
        tasks = read(run / 'development.json') if arm == 'diagnostic' else prompts
        start = time.monotonic()
        path = run / (arm + '.jsonl')
        with path.open('x') as out:
            for i, prompt in enumerate(tasks):
                begin, wall = time.monotonic(), time.time()

                def guard():
                    tick(run, auth)
                    need(
                        max(time.monotonic() - begin, time.time() - wall) < RECIPE['task_seconds'],
                        'Task deadline',
                    )

                guard()
                result = answer(model, tok, prompt, evidence, guard)
                guard()
                out.write(
                    json.dumps(dict(index=i, seconds=time.monotonic() - begin, **result), allow_nan=False)
                    + '\n'
                )
                if (i + 1) % 10 == 0 or i + 1 == len(tasks):
                    out.flush()
                    os.fsync(out.fileno())
                    progress(run, arm, completed=i + 1, total=len(tasks))
        summaries[arm] = dict(sha256=sha(path), seconds=time.monotonic() - start)
        write(run / 'journals.json', summaries)
    tick(run, auth)


if __name__ == '__main__':
    main()
