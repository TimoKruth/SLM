"""Evaluate the effect of ordering the unchanged original training batches."""

import json
import math
from collections import Counter, defaultdict

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import legacy_scorer
from screening.prepare import need
from tools.screen_report import read

from . import study_learning as first
from .learning_batches import order, table, unpack
from .study_blind import delta
from .study_compact import outputs
from .study_exam import development
from .study_grounding_eval import breadth
from .study_long import routes

ARMS = ['sorted1', 'sorted2']
PRIOR = ROOT / 'runs/learning-2026-12-30'
PUBLISHED = first.REPORTS / 'aggregate.json'
RECIPE = dict(
    first.RECIPE,
    phases=['curriculum'],
    arms=ARMS,
    seconds=900,
    source='2f62220a8162f5fefd2ffad46c1ec7256797cc28c5247d45f231b44a72e581a3',
)


def worker(phase):
    return 'fastcycle.curriculum_worker'


def inputs(run):
    return first.inputs(run) + [
        PUBLISHED,
        first.REPORTS / 'CURRICULUM_PROTOCOL.md',
        *(ROOT / 'fastcycle' / f'{name}.py' for name in ('curriculum_worker', 'study_learning')),
        *(PRIOR / k / 'development.jsonl' for k in ('raw1', 'raw2')),
    ]


def prepare(run):
    first.prepare(run)
    need(sha(PUBLISHED) == RECIPE['source'], 'Changed original study')
    prior = read(PUBLISHED)
    for k in ('raw1', 'raw2'):
        need(sha(PRIOR / k / 'development.jsonl') == prior['training'][k]['dev']['sha256'], 'Reference drift')
    return dict(development=1021, recall=288, source=sha(PUBLISHED), window=400, choices=1600)


def batches(seed, losses):
    data = table('raw', seed)
    tasks = first.data.schedule(seed)
    perm = order(tasks, losses, 400)
    need(sorted(perm) == list(range(len(tasks))), 'Missing or duplicate batch')
    for j, (task, i) in enumerate(zip(tasks, perm, strict=True)):
        need((i == j or task == tasks[i] == 'option') and i // 400 == j // 400, 'Invalid slot')
        x, y = unpack(data, task, i)
        language = task in ('language', 'fact')
        tokens = int(np.count_nonzero(x[:, 1:] if language else x))
        targets = int(y.sum()) if language else len(y) * (2 if task == 'span' else 1)
        yield task, x, y, tokens, targets, i


def check_training(folder, item, seed, losses):
    path = folder / 'model.safetensors'
    log = folder / 'steps.jsonl'
    need(
        sha(path) == item['weights']
        and sha(log) == item['steps']
        and first.prior.check_endpoint(path, True) == item['trainable'] == first.prior.trainable('frozen'),
        'Endpoint drift',
    )
    elapsed = tokens = targets = 0
    counts = defaultdict(Counter)
    stream = batches(seed, losses)
    for i, (line, (task, x, _, n, t, slot)) in enumerate(
        zip(log.read_bytes().splitlines(), stream, strict=True), 1
    ):
        row = json.loads(line)
        tokens += n
        targets += t
        need(
            row['step'] == i
            and row['batch'] == slot
            and row['task'] == task
            and row['lr'] == first.rate(i)
            and row['tokens'] == tokens
            and row['targets'] == targets
            and elapsed < row['seconds']
            and math.isfinite(row['loss'])
            and 0 <= row['norm'] < math.inf,
            'Training trace drift',
        )
        elapsed = row['seconds']
        counts[task].update(steps=1, examples=len(x), tokens=n, targets=t, clipped=int(row['norm'] > 1))
    need(elapsed == item['train_seconds'] and i == RECIPE['updates'], 'Incomplete training')
    return dict(
        counts=counts, tokens=tokens, targets=targets, positions_per_second=round(tokens / elapsed, 2)
    )


def report(run, plan, timings):
    info = read(run / 'results.json')
    results = info['fits']
    need(
        read(run / 'status.json')['deadline'] <= first.END
        and set(results) == set(ARMS)
        and timings['curriculum']['observed_training_steps'] == 6400,
        'Incomplete curriculum',
    )
    losses, summary = first.training_difficulty(run, info)
    prior = read(PUBLISHED)
    dev = development()
    scorer = legacy_scorer()
    control = first.baseline()
    sources = [t['source'] for t, _ in dev]
    choices = [i for i, r in enumerate(control) if r['method'] == 'option']
    metrics, recall, paired = {}, {}, {}
    for k, seed in zip(ARMS, RECIPE['seeds'], strict=True):
        base = 'raw' + k[-1]
        ref = prior['metrics'][base]
        reference, _ = outputs(PRIOR / base / 'development.jsonl', 1021, prior['training'][base]['dev'])
        stats, a = breadth(dev, reference, scorer)
        need(
            stats['correct'] == ref['correct'] and routes(reference, a) == ref['by_route'], 'Reference drift'
        )
        item = results[k]
        rows, elapsed = outputs(run / k / 'development.jsonl', 1021, item['dev'])
        need(all(p['method'] == q['method'] for p, q in zip(control, rows, strict=True)), 'Routing drift')
        stats, b = breadth(dev, rows, scorer)
        fit = check_training(run / k, item, seed, losses[str(seed)])
        need(
            all(
                v[f] == ref['training']['counts'][task][f]
                for task, v in fit['counts'].items()
                for f in ('steps', 'examples', 'tokens', 'targets')
            ),
            'Exposure drift',
        )
        metrics[k] = dict(
            **stats, by_route=routes(rows, b), training=fit, inference_seconds=round(elapsed, 4)
        )
        recall[k] = first.score_recall(run / k / 'recall.jsonl', item['recall'])
        paired[k + '_vs_' + base] = dict(
            overall=delta(sources, a, b), choices=delta(*[[v[i] for i in choices] for v in (sources, a, b)])
        )
    return dict(
        coverage=plan['coverage'],
        training=results,
        difficulty=summary,
        metrics=metrics,
        paired=paired,
        recall=recall,
    )
