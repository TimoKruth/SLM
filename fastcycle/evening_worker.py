"""Generate both sets of answers from question strings only."""

import gc
import time

import numpy as np

from benchmark_eval.storage import sha, write
from screening.worker import progress
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import choice_order as choice
from . import study_evening as study
from .learning_worker import assess, init
from .long_worker import model_for
from .study_joint import parent


def main():
    monitor = globals()['_slm_perf']
    run, guard, _ = init('evening', study.RECIPE, monitor)
    import mlx.core as mx

    tok = load_tokenizer(parent())
    questions = read(run / 'requests.json')
    _, _, choices, other = study.partition(tok, questions)
    results = {}

    def notify(name, stage):
        return lambda done, total: progress(
            run, 'evening', arm=name, stage=stage, completed=done, total=total
        )

    for name, policy in study.policies().items():
        guard()
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        folder = run / name
        folder.mkdir(mode=0o700)
        path = study.weights(policy)
        model = model_for(12, path)
        model.eval()
        mode = policy.split('-')[1]
        begin = time.monotonic()
        scores = choice.rank(model, tok, choices, mode, guard, notify(name, 'choices'))
        n = sum(choice.counts(choice.parse_options(q))[mode] for q in choices)
        np.save(folder / 'scores.npy', scores, allow_pickle=False)
        answer = assess(model, tok, other, folder / 'other.jsonl', guard, notify(name, 'other'))
        elapsed = time.monotonic() - begin
        results[name] = dict(
            weights=sha(path),
            policy=policy,
            evaluations=n,
            scores=sha(folder / 'scores.npy'),
            other=answer,
            seconds=elapsed,
            peak_mib=round(mx.get_peak_memory() / 2**20, 2),
        )
        write(run / 'journals.json', results)
        del model
    guard()


if __name__ == '__main__':
    main()
