"""Generate and rank without labels. Seal both journals before reading the key."""

import argparse
import gc
import json
import os
import time
from pathlib import Path

from benchmark_eval.storage import read_plan, sha, write
from screening.prepare import need
from screening.worker import progress, tick
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import study_matched as study
from .decoding import decode
from .power_budget import Pacer
from .scratch_worker import development
from .select_worker import score_batch


def predict(model, tok, prompts, guard, notify, journal):
    stops = {tok.token_to_id(t) for t in ('<eos>', '<bos>', '<pad>', '<question>')}
    rows = []
    with journal.open('x') as out:
        for i in range(0, len(prompts), 4):
            guard()
            group = [study.panel.encode(tok, p) for p in prompts[i : i + 4]]
            need(all(pairs and len(pairs) == 4 for pairs in group), 'Encoding mismatch')
            generated = decode(model, [pairs[0][0] for pairs in group], study.panel.LIMIT, guard, stops)
            for pairs, tokens in zip(group, generated, strict=True):
                guard()
                scores = score_batch(model, pairs)
                row = dict(
                    scores=scores,
                    lengths=[len(t) for _, t in pairs],
                    text=tok.decode(tokens),
                    tokens=len(tokens),
                    cutoff=len(tokens) == study.panel.LIMIT,
                )
                rows.append(row)
                out.write(json.dumps(row, allow_nan=False) + '\n')
            out.flush()
            os.fsync(out.fileno())
            notify(len(rows))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', required=True)
    args = parser.parse_args()
    run = args.run
    need(run == study.RUN and args.phase == study.PHASE, 'Invalid benchmark')
    auth = read(run / 'authorization.json')
    plan, _ = read_plan(run, auth['plan_sha256'])
    need(
        plan['recipe'] == study.RECIPE and auth['budget_seconds'] == study.RECIPE['seconds'], 'Invalid budget'
    )
    guard = Pacer(run, lambda: tick(run, auth), auth['deadline'], require_admission=True)
    guard()
    import mlx.core as mx

    from slm.model import LanguageModel, ModelConfig

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(20 * 2**30)
    mx.set_cache_limit(2 * 2**30)
    prompts = read(run / 'requests.json')
    journals = {}
    timing = {}
    losses = {}
    for i, (arm, f) in enumerate(study.models().items()):
        guard()
        need(sha(f.weights) == plan['coverage']['weights'][arm], 'Changed decoder')
        tok = load_tokenizer(f)
        model = LanguageModel(ModelConfig(**f.config))
        model.load_weights(str(f.weights), strict=True)
        model.eval()
        mx.eval(model.parameters())

        def notify(n):
            progress(run, study.PHASE, arm=arm, completed=i * len(prompts) + n, total=2 * len(prompts))

        begin = time.monotonic()
        rows = predict(model, tok, prompts, guard, notify, run / (arm + '.jsonl'))
        timing[arm] = time.monotonic() - begin
        write(run / (arm + '.json'), rows)
        journals[arm] = sha(run / (arm + '.json'))
        guard()
        losses[arm] = development(model, study.train.prior.RUN, guard)
        del model
        gc.collect()
        mx.clear_cache()
    guard()
    write(run / 'locked.json', dict(at=time.time(), journals=journals, plan=auth['plan_sha256']))
    for path in ('requests.json', 'selection.json'):
        need(sha(run / path) == plan['inputs'][str(run / path)], 'Changed draw')
    results = study.score(run, plan['coverage'], guard)
    guard()
    write(
        run / 'results.json', dict(**results, losses=losses, seconds=timing, locked=sha(run / 'locked.json'))
    )


if __name__ == '__main__':
    main()
