"""Apply the training-loss curriculum to the original unfiltered batches."""

import gc
import math

from benchmark_eval.storage import sha, write
from screening.prepare import need
from screening.worker import progress
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import study_curriculum as study
from .learning_batches import table, unpack
from .learning_worker import assess, fit, init, train_events
from .long_worker import model_for
from .study_joint import parent


def measure(run, model, guard):
    import mlx.core as mx

    from .joint_model import option_objective

    model.eval()
    scores = {}
    for seed in study.RECIPE['seeds']:
        records = table('raw', seed)
        losses = []
        for i, task in enumerate(study.first.data.schedule(seed)):
            if task != 'option':
                continue
            guard()
            x, y = unpack(records, task, i)
            loss = option_objective(model, mx.array(x.astype('int32')), mx.array(y)).item()
            need(math.isfinite(loss) and loss >= 0, 'Invalid training loss')
            losses.append(loss)
            if len(losses) % 100 == 0:
                progress(
                    run, 'curriculum', arm=str(seed), stage='difficulty', completed=len(losses), total=1600
                )
        need(len(losses) == 1600, 'Missing difficulty labels')
        scores[str(seed)] = losses
    write(run / 'difficulty.json', scores)
    return scores


def main():
    monitor = globals()['_slm_perf']
    run, guard, plan = init('curriculum', study.RECIPE, monitor)
    import mlx.core as mx

    tok = load_tokenizer(parent())
    dev = read(study.first.prior.PROMPTS)['questions']
    recall = read(study.first.QUESTIONS)
    scores = measure(run, model_for(12), guard)
    results = dict(difficulty=sha(run / 'difficulty.json'), fits={})
    elapsed = 0.0

    def notify(name, stage):
        return lambda done, total: progress(
            run, 'curriculum', arm=name, stage=stage, completed=done, total=total
        )

    for index, name in enumerate(study.ARMS):
        guard()
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        seed = study.RECIPE['seeds'][index]
        mx.random.seed(seed)
        model = model_for(12)
        folder = run / name
        events = train_events(run, 'curriculum', name, monitor, 6400, index * 3200, elapsed)
        item = fit(
            folder,
            model,
            study.batches(seed, scores[str(seed)]),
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
        results['fits'][name] = item
        write(run / 'results.json', results)
        del model
    guard()


if __name__ == '__main__':
    main()
