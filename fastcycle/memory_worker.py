"""One fixed pass over the shared CPU encoder and a pair of small answer memories."""

import argparse
import os
import time
from pathlib import Path

import numpy as np

from benchmark_eval.storage import sha, write
from screening.prepare import need
from screening.worker import progress, tick
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import answer_memory as head
from . import study_memory as study
from .cpu_reserve import Guard
from .long_worker import model_for
from .study_joint import parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['memory'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    need(
        run == study.RUN
        and globals()['_slm_perf'].mode == 'light'
        and auth['budget_seconds'] == study.RECIPE['seconds']
        and auth['deadline'] <= study.END,
        'Invalid memory study or deadline',
    )
    need(
        all(
            os.environ.get(k) == '1'
            for k in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')
        ),
        'Single-thread math required',
    )
    guard = Guard(run, lambda: tick(run, auth), study.END)
    guard()
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    need(mx.default_device() == mx.cpu, 'Wrong device')
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    tok = load_tokenizer(parent())
    model = model_for(12)
    rows = read(study.FACTS)
    files, stages, sizes = {}, {}, {}

    def encode(prompts, stage):
        def notify(done, total):
            progress(run, 'memory', stage=stage, completed=done, total=total)

        start = time.monotonic()
        h = head.encode(model, tok, prompts, guard, notify)
        stages[stage] = time.monotonic() - start
        return h

    def save(name, **values):
        with (run / name).open('xb') as f:
            if name.endswith('.npz'):
                np.savez(f, **values)
            else:
                np.save(f, values['hidden'], allow_pickle=False)
        files[name] = sha(run / name)

    for fold in 'ab':
        qs, labels = study.training(study.half(rows, fold))
        features = encode(qs, f'encode-{fold}')
        save(f'train-{fold}.npz', hidden=features)
        guard()
        start = time.monotonic()
        state = head.fit(qs, features, labels, 96)
        stages[f'fit-{fold}'] = time.monotonic() - start
        save(f'fit-{fold}.npz', **state)
        sizes[fold] = {k: v.nbytes for k, v in state.items()}
    prompts = study.probes(rows)
    hidden = encode(prompts, 'probes')
    save('probes.npy', hidden=hidden)
    for fold in 'ab':
        guard()
        with np.load(run / f'fit-{fold}.npz', allow_pickle=False) as fit:
            state = dict(fit)
        start = time.monotonic()
        scores = head.predict(prompts, hidden, state)
        for s in scores.values():
            head.decide(s)
        stages[f'predict-{fold}'] = time.monotonic() - start
        save(f'scores-{fold}.npz', **scores)
    guard.next = 0
    guard()
    write(
        run / 'results.json',
        dict(files=files, stages=stages, sizes=sizes, device='cpu', power_digest=sha(run / 'battery.jsonl')),
    )


if __name__ == '__main__':
    main()
