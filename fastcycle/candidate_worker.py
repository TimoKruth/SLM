"""Cache option states once and fit the paired training schedules."""

import argparse
import time
from pathlib import Path

import numpy as np

from benchmark_eval.storage import sha, write
from screening.prepare import need
from screening.worker import progress
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import gap
from .candidate_model import POLICIES, base_scores, epoch_order, features, head, objective
from .joint_worker import make_step
from .study_candidates import RECIPE, parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['candidates'], required=True)
    run = parser.parse_args().run
    monitor = globals()['_slm_perf']
    guard = gap.init(run, 'candidates', RECIPE['seconds'], monitor)
    import mlx.core as mx
    import mlx.optimizers as optim

    from slm.model import ModelConfig

    from .joint_model import JointModel

    files = parent()
    tok = load_tokenizer(files)
    model = JointModel(ModelConfig(**files.config), 4)
    model.load_weights(str(gap.WEIGHTS))
    model.eval()
    mx.eval(model.parameters())
    prompts, targets = zip(*read(run / 'examples.json'), strict=True)
    targets = np.array(targets, dtype=np.int32)
    n = len(prompts)
    t0 = time.monotonic()

    def extract(rows, offset):
        parts = []
        for i in range(0, len(rows), 128):
            parts.append(features(model, tok, rows[i : i + 128], guard))
            progress(run, 'candidates', completed=offset + min(len(rows), i + 128), total=n + 723)
        return tuple(np.concatenate(a) for a in zip(*parts, strict=True))

    train = extract(prompts, 0)
    dev = extract(read(run / 'requests.json'), n)
    elapsed = time.monotonic() - t0
    base = base_scores(*train[1:])
    true = base[np.arange(n), targets].copy()
    base[np.arange(n), targets] = -1e9
    difficulty = base.max(axis=1) - true
    store = dict(dual=dev[1], valid=dev[2])
    fits = {}
    step = 0
    start = time.monotonic()
    for kind in POLICIES[:4]:
        for seed in gap.SEEDS:
            guard()
            mx.random.seed(seed)
            rng = np.random.default_rng(seed)
            net = head(kind, train[0].shape[-1])
            opt = optim.AdamW(learning_rate=3e-4, bias_correction=True)
            opt.init(net.trainable_parameters())
            update = make_step(net, opt, objective)
            history = []
            losses = []
            t = time.monotonic()
            for epoch in range(4):
                order = epoch_order(difficulty, rng, epoch, kind == 'curriculum')
                history.append(order)
                for pos in range(0, n, 64):
                    guard()
                    indices = order[pos : pos + 64]
                    valid = np.arange(64) < len(indices)
                    indices = np.resize(indices, 64)
                    with monitor.span('slm.train.main.step'):
                        loss, norm = update(
                            mx.array(3e-4),
                            *(mx.array(a[indices]) for a in train),
                            mx.array(targets[indices]),
                            mx.array(valid.astype(np.float32)),
                            mx.array(0.5 if kind == 'comparator' else 0.0),
                        )
                        mx.eval(loss, norm, net.parameters(), opt.state)
                    value = loss.item()
                    need(np.isfinite(value) and np.isfinite(norm.item()), 'Diverged')
                    losses.append(value)
                    step += 1
                    row = dict(step=step, loss=value, elapsed=time.monotonic() - start)
                    monitor.event(row)
                    if step % 50 == 0:
                        progress(run, 'candidates', **row)
            label = f'{kind}-{seed}'
            path = run / (label + '.safetensors')
            net.save_weights(str(path))
            net.eval()
            store[label] = np.asarray(net(*map(mx.array, dev)))
            drawn = np.concatenate(history)
            fits[label] = dict(
                weights=sha(path),
                steps=len(losses),
                loss=float(np.mean(losses[-50:])),
                unique=len(np.unique(drawn)),
                draws=len(drawn),
                hard_draws=int((difficulty[drawn] >= -0.8).sum()),
                seconds=round(time.monotonic() - t, 3),
            )
            guard()
    path = run / 'scores.npz'
    np.savez(path, **store)
    write(
        run / 'final.json',
        dict(
            scores=sha(path),
            fits=fits,
            feature_seconds=round(elapsed, 3),
            peak_mib=round(mx.get_peak_memory() / 2**20, 2),
        ),
    )
    guard()


if __name__ == '__main__':
    main()
