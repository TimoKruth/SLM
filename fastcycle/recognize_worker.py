"""Score candidate completions in padded causal batches. Only project answer positions."""

import argparse
import time
from pathlib import Path

import numpy as np

from benchmark_eval.storage import sha, write
from screening.prepare import need
from screening.worker import progress, tick
from slm.artifacts import load_tokenizer, resolve_model
from tools.screen_report import read

from .recognition import CONTROL, RECIPE, checkpoints, encode


def score_batch(model, examples):
    import mlx.core as mx
    import mlx.nn as nn

    width = max(len(p) + len(t) - 1 for p, t in examples)
    width = ((width + 7) // 8) * 8
    n = len(examples)
    ids = np.zeros((n, width), dtype=np.int32)
    pos = np.zeros((n, 3), dtype=np.int32)
    labels = np.zeros_like(pos)
    mask = np.zeros_like(pos)
    for i, (p, t) in enumerate(examples):
        ids[i, : len(p) + len(t) - 1] = p + t[:-1]
        pos[i, : len(t)] = np.arange(len(p) - 1, len(p) + len(t) - 1)
        labels[i, : len(t)] = t
        mask[i, : len(t)] = 1
    h = model.embedding(mx.array(ids))
    for block in model.blocks:
        h = block(h)
    h = h[mx.arange(n)[:, None], mx.array(pos)]
    logits = model.embedding.as_linear(model.norm(h))
    logp = mx.take_along_axis(nn.log_softmax(logits, axis=-1), mx.array(labels)[:, :, None], axis=-1)[:, :, 0]
    return (logp * mx.array(mask)).sum(axis=1).tolist()


def score(model, examples, batch, guard):
    result = []
    for i in range(0, len(examples), batch):
        guard()
        result.extend(score_batch(model, examples[i : i + batch]))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', required=True)
    args = parser.parse_args()
    run, arm = args.run, args.phase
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
    path, digest = checkpoints()[arm]
    files = resolve_model(path.parent.parent, path.parent.name)
    need(sha(files.weights) == digest, 'Wrong model')
    model = LanguageModel(ModelConfig(**files.config))
    model.load_weights(str(path))
    model.eval()
    mx.eval(model.parameters())
    tok = load_tokenizer(files)
    rows = read(run / 'cases.json')
    examples = [encode(tok, r['question'], v) for r in rows for v in r['options']]
    unique = sorted({v for r in rows for v in r['options']})
    blank = [encode(tok, CONTROL, v) for v in unique]
    perf = {}
    if arm == 'base':
        # Interleave three warm fixed-work samples per batch size.
        probe = examples[::32]
        reference = None
        for size in (1, 8, 32):
            score_batch(model, probe[:size])
            perf[str(size)] = []
        for order in ((1, 8, 32), (8, 32, 1), (32, 1, 8)):
            for size in order:
                started = time.monotonic()
                sample = score(model, probe, size, guard)
                perf[str(size)].append(time.monotonic() - started)
                if reference is None:
                    reference = sample
                need(np.allclose(sample, reference, atol=0.003, rtol=0.0001), 'Batch mismatch')
    start = time.monotonic()
    values = score(model, examples, RECIPE['batch'], guard)
    priors = dict(zip(unique, score(model, blank, RECIPE['batch'], guard), strict=True))
    seconds = time.monotonic() - start
    guard()
    raw = run / (arm + '.json')
    write(raw, [[values[4 * i : 4 * i + 4], [priors[v] for v in r['options']]] for i, r in enumerate(rows)])
    write(
        run / (arm + '.verified.json'),
        dict(
            sha256=sha(raw),
            weights=digest,
            seconds=seconds,
            scored=len(values) + len(unique),
            probe_seconds=perf,
        ),
    )
    progress(run, arm, completed=len(rows))


if __name__ == '__main__':
    main()
