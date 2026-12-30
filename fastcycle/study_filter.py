"""Estimate filtering before interleaving with the same two training seeds."""

import json
import math
from collections import Counter, defaultdict

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import legacy_scorer
from screening.prepare import need
from tools.screen_report import read

from . import filter_data
from . import study_learning as first
from .study_blind import delta
from .study_compact import outputs
from .study_exam import development
from .study_grounding_eval import breadth
from .study_long import routes

ARMS = ['filter1', 'filter2']
REFERENCES = ['raw1', 'raw2', 'clean1', 'clean2']
PRIOR = ROOT / 'runs/learning-2026-12-30'
PUBLISHED = first.REPORTS / 'aggregate.json'
RECIPE = dict(
    first.RECIPE,
    phases=['filter'],
    arms=ARMS,
    seconds=1000,
    source='2f62220a8162f5fefd2ffad46c1ec7256797cc28c5247d45f231b44a72e581a3',
)


def worker(phase):
    return 'fastcycle.filter_worker'


def inputs(run):
    return first.inputs(run) + [
        PUBLISHED,
        first.REPORTS / 'FILTER_PROTOCOL.md',
        *(ROOT / 'fastcycle' / f'{name}.py' for name in ('filter_data', 'filter_worker', 'study_learning')),
        *(PRIOR / k / 'development.jsonl' for k in REFERENCES),
        *(run / 'data' / f'filter-{s}.npz' for s in RECIPE['seeds']),
    ]


def prepare(run):
    first.prepare(run)
    need(sha(PUBLISHED) == RECIPE['source'], 'Changed original study')
    prior = read(PUBLISHED)
    for k in REFERENCES:
        need(sha(PRIOR / k / 'development.jsonl') == prior['training'][k]['dev']['sha256'], 'Reference drift')
    return dict(seeds=filter_data.build(run / 'data'), development=1021, recall=288, source=sha(PUBLISHED))


def check_training(run, name, item, seed):
    folder = run / name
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
    stream = filter_data.batches(run / 'data', seed)
    for i, (line, (task, x, _, n, t, slot)) in enumerate(
        zip(log.read_bytes().splitlines(), stream, strict=True), 1
    ):
        row = json.loads(line)
        tokens += n
        targets += t
        need(
            row['step'] == i
            and row['batch'] == slot == i - 1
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
    results = read(run / 'results.json')
    need(
        read(run / 'status.json')['deadline'] <= first.END
        and set(results) == set(ARMS)
        and timings['filter']['observed_training_steps'] == 6400,
        'Incomplete filter campaign',
    )
    prior = read(PUBLISHED)
    dev = development()
    scorer = legacy_scorer()
    control = first.baseline()
    sources = [t['source'] for t, _ in dev]
    choices = [i for i, r in enumerate(control) if r['method'] == 'option']
    hits, metrics, recall, paired = {}, {}, {}, {}
    for k in [*REFERENCES, *ARMS]:
        current = k in ARMS
        folder = (run if current else PRIOR) / k
        item = results[k] if current else prior['training'][k]
        rows, elapsed = outputs(folder / 'development.jsonl', 1021, item['dev'])
        need(all(a['method'] == b['method'] for a, b in zip(control, rows, strict=True)), 'Routing drift')
        stats, hits[k] = breadth(dev, rows, scorer)
        score = dict(**stats, by_route=routes(rows, hits[k]), inference_seconds=round(elapsed, 4))
        if current:
            seed = RECIPE['seeds'][ARMS.index(k)]
            need(
                sha(run / 'data' / f'filter-{seed}.npz') == plan['coverage']['seeds'][str(seed)]['sha256'],
                'Batch drift',
            )
            metrics[k] = dict(**score, training=check_training(run, k, item, seed))
            recall[k] = first.score_recall(folder / 'recall.jsonl', item['recall'])
        else:
            need(all(v == prior['metrics'][k][key] for key, v in score.items()), 'Reference score drift')
    for s in ('1', '2'):
        for a, b in [('raw' + s, 'filter' + s), ('filter' + s, 'clean' + s)]:
            paired[b + '_vs_' + a] = dict(
                overall=delta(sources, hits[a], hits[b]),
                choices=delta(*[[v[i] for i in choices] for v in (sources, hits[a], hits[b])]),
            )
    return dict(coverage=plan['coverage'], training=results, metrics=metrics, paired=paired, recall=recall)
