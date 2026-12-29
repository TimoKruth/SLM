"""One private, measured development pass. No reference fields enter the model."""

import argparse
import json
import os
import time
from pathlib import Path

from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import legacy_scorer, load_tasks
from screening.policy import score
from screening.prepare import CHECKPOINT_SHA256, DEV, need
from screening.worker import progress, tick
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from .batched import groups, model_files
from .decoding import decode
from .select_worker import score_batch
from .selection import candidates, choose, encode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['development'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')

    def guard():
        tick(run, auth)

    guard()
    need(globals()['_slm_perf'].mode == 'light', 'Monitoring required')
    import mlx.core as mx

    from slm.model import LanguageModel, ModelConfig

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    files = model_files()
    need(sha(files.weights) == CHECKPOINT_SHA256, 'Weights changed')
    model = LanguageModel(ModelConfig(**files.config))
    model.load_weights(str(files.weights))
    model.eval()
    mx.eval(model.parameters())
    tok = load_tokenizer(files)
    stops = {tok.token_to_id(t) for t in ('<eos>', '<bos>', '<pad>', '<question>')}
    start = time.monotonic()
    tasks = load_tasks(DEV)
    rows = {}
    for i, t in enumerate(tasks):
        answers = candidates(t)
        if answers:
            guard()
            examples = encode(tok, t, False)
            scores = score_batch(model, examples)
            lengths = [len(target) for _, target in examples]
            j = choose(scores, lengths, True)
            rows[i] = dict(text=answers[j], scores=scores, tokens=lengths[j] - 1, stop='selected')
            if len(rows) % 50 == 0:
                progress(run, 'development', completed=len(rows), total=len(tasks))
    rank = time.monotonic()
    for batch in groups(tasks, tok):
        result = decode(model, [ids for _, ids in batch], 256, guard, stops)
        for (i, _), ids in zip(batch, result, strict=True):
            rows[i] = dict(
                text=tok.decode(ids),
                tokens=len(ids),
                ids=ids,
                stop='token_limit' if len(ids) == 256 else 'special_token',
            )
        progress(run, 'development', completed=len(rows), total=len(tasks))
    finish = time.monotonic()
    scorer = legacy_scorer()
    path = run / 'answers.jsonl'
    with path.open('x') as out:
        for i, t in enumerate(tasks):
            guard()
            row = rows[i]
            row.update(source=t['source'], id=t['id'], metrics=score(t, 'original', row, scorer))
            out.write(json.dumps(row, allow_nan=False) + '\n')
        out.flush()
        os.fsync(out.fileno())
    write(
        run / 'development.json',
        dict(
            sha256=sha(path),
            rank_seconds=rank - start,
            decode_seconds=finish - rank,
            including_scoring_seconds=time.monotonic() - start,
        ),
    )
    guard()


if __name__ == '__main__':
    main()
