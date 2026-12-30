"""Use the original numerical path, varying only the precomputed queues."""

import gc

from benchmark_eval.storage import write
from screening.worker import progress
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import study_filter as study
from .filter_data import batches
from .learning_worker import assess, fit, init, train_events
from .long_worker import model_for
from .study_joint import parent


def main():
    monitor = globals()['_slm_perf']
    run, guard, plan = init('filter', study.RECIPE, monitor)
    import mlx.core as mx

    tok = load_tokenizer(parent())
    dev = read(study.first.prior.PROMPTS)['questions']
    recall = read(study.first.QUESTIONS)
    results = {}
    elapsed = 0.0

    def notify(name, stage):
        return lambda done, total: progress(run, 'filter', arm=name, stage=stage, completed=done, total=total)

    for index, name in enumerate(study.ARMS):
        guard()
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        seed = study.RECIPE['seeds'][index]
        mx.random.seed(seed)
        model = model_for(12)
        folder = run / name
        events = train_events(run, 'filter', name, monitor, 6400, index * 3200, elapsed)
        item = fit(
            folder,
            model,
            batches(run / 'data', seed),
            study.RECIPE['peak'],
            study.first.rate,
            800,
            guard,
            monitor,
            events,
            plan,
        )
        elapsed += item['train_seconds']
        item['dev'] = assess(
            model, tok, dev, folder / 'development.jsonl', guard, notify(name, 'development')
        )
        item['recall'] = assess(
            model, tok, recall, folder / 'recall.jsonl', guard, notify(name, 'recall'), 16
        )
        results[name] = item
        write(run / 'results.json', results)
        del model
    guard()


if __name__ == '__main__':
    main()
