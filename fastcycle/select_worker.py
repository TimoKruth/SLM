"""One monitored, batched pass over explicit choice questions."""

import argparse
import time
from pathlib import Path

import numpy as np

from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import load_tasks
from prompt_study.policy import CHOICE_SOURCES
from screening.prepare import need
from screening.worker import progress, tick
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from .decoding import probe
from .selection import SUITES, encode, model_files


def score_batch(model, examples):
    import mlx.core as mx
    import mlx.nn as nn

    n = len(examples)
    width = max(len(p) + len(t) - 1 for p, t in examples)
    ids = np.zeros((n, width), dtype=np.int32)
    positions = []
    labels = []
    for i, (prompt, target) in enumerate(examples):
        ids[i, : len(prompt) + len(target) - 1] = prompt + target[:-1]
        positions.extend(range(i * width + len(prompt) - 1, i * width + len(prompt) + len(target) - 1))
        labels.extend(target)
    h = model.embedding(mx.array(ids))
    for block in model.blocks:
        h = block(h)
    h = h.reshape(-1, h.shape[-1])[mx.array(positions)]
    logits = model.embedding.as_linear(model.norm(h))
    values = -nn.losses.cross_entropy(logits, mx.array(labels), reduction='none')
    offsets = np.cumsum([0] + [len(t) for _, t in examples[:-1]])
    return np.add.reduceat(np.asarray(values, dtype=np.float64), offsets).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['rank'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    tick(run, auth)
    need(globals()['_slm_perf'].mode == 'light', 'Monitoring required')
    import mlx.core as mx

    from slm.model import LanguageModel, ModelConfig

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    files = model_files()
    need(sha(files.weights) == read(run / 'plan.json')['coverage']['weights'], 'Wrong weights')
    tok = load_tokenizer(files)
    model = LanguageModel(ModelConfig(**files.config))
    model.load_weights(str(files.weights))
    model.eval()
    mx.eval(model.parameters())
    output = {}
    times = {}
    done = 0
    for name, path in SUITES.items():
        rows = []
        start = time.monotonic()
        for task in load_tasks(path):
            if task['source'] not in CHOICE_SOURCES:
                continue
            tick(run, auth)
            scores = score_batch(model, encode(tok, task, name == 'pilot'))
            rows.append(dict(source=task['source'], id=task['id'], scores=scores))
            done += 1
            if done % 25 == 0:
                progress(run, 'rank', completed=done, total=410)
        times[name] = time.monotonic() - start
        output[name] = rows
    tick(run, auth)
    write(run / 'scores.json', output)
    timing = probe(model, tok, lambda: tick(run, auth))
    write(run / 'rank.json', dict(sha256=sha(run / 'scores.json'), seconds=times, decode=timing))
    progress(run, 'rank', completed=done, total=410)


if __name__ == '__main__':
    main()
