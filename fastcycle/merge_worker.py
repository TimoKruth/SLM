"""Create one averaged network at a time and score all order policies in one pass."""

import gc
import time

import numpy as np

from benchmark_eval.storage import sha, write
from screening.worker import progress
from slm.artifacts import load_tokenizer

from . import study_merge as study
from .learning_worker import assess, init
from .long_worker import model_for
from .study_joint import parent


def main():
    monitor = globals()['_slm_perf']
    run, guard, _ = init('merge', study.RECIPE, monitor)
    import mlx.core as mx

    tok = load_tokenizer(parent())
    _, _, choices, other = study.partition()
    results = {}

    def notify(name, stage):
        return lambda done, total: progress(run, 'merge', arm=name, stage=stage, completed=done, total=total)

    for name, members in study.NETWORKS.items():
        guard()
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        folder = run / name
        folder.mkdir(mode=0o700)
        path = study.first.gap.WEIGHTS
        if members:
            params = {}
            for key, value in study.mean_tensors([study.member(m) for m in members], path):
                guard()
                params[key] = mx.array(value)
            path = folder / 'model.safetensors'
            mx.save_safetensors(str(path), params)
            del params
        model = model_for(12, path)
        model.eval()
        begin = time.monotonic()
        scores = study.choice.rank(model, tok, choices, 'calibrated', guard, notify(name, 'choices'))
        elapsed = time.monotonic() - begin
        np.save(folder / 'scores.npy', scores, allow_pickle=False)
        meta = assess(model, tok, other, folder / 'other.jsonl', guard, notify(name, 'other'))
        results[name] = dict(
            weights=sha(path),
            scores=sha(folder / 'scores.npy'),
            other=meta,
            choice_seconds=elapsed,
            peak_mib=round(mx.get_peak_memory() / 2**20, 2),
        )
        write(run / 'results.json', results)
        del model
    guard()


if __name__ == '__main__':
    main()
