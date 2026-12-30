"""Audit original-train data policy, ordering and controlled repetition on two seeds."""

import json
import math
from collections import Counter, defaultdict
from datetime import datetime

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import legacy_scorer, normalized
from screening.prepare import need
from tools.screen_report import read

from . import gap
from . import learning_data as data
from . import study_ablation as prior
from .learning_batches import batches, order, validate
from .study_blind import delta
from .study_compact import outputs
from .study_depth import baseline
from .study_exam import development
from .study_grounding_eval import breadth
from .study_long import routes

REPORTS = ROOT / 'reports/learning-2026-12-30'
END = datetime.fromisoformat('2026-12-30T21:00:00+01:00').timestamp()
ARMS = [k + '1' for k in data.NAMES] + [k + '2' for k in reversed(data.NAMES)]
CONTROL = {'clean': 'raw', 'ordered': 'clean', 'repeat': 'clean'}
RECIPE = dict(
    seconds=3000,
    phases=['learning'],
    arms=ARMS,
    seeds=data.SEEDS,
    updates=data.UPDATES,
    peak=8e-6,
    base=gap.BASE,
    end=END,
    manifest='9790372594f203274036b6a868bc4a599a2c8d11466d5a00e3dce490b93a25fc',
)
FOLDER = data.ROOT_DATA
MANIFEST = FOLDER / 'manifest.json'
QUESTIONS = FOLDER / 'recall.json'
ANSWERS = FOLDER / 'answers.json'


def worker(phase):
    return 'fastcycle.learning_worker'


def inputs(run):
    return (
        prior.inputs(run)
        + [
            ROOT / 'fastcycle' / f'{file}.py'
            for file in ('learning_data', 'study_ablation', 'learning_batches', 'learning_worker')
        ]
        + [
            REPORTS / 'PROTOCOL.md',
            MANIFEST,
            QUESTIONS,
            ANSWERS,
            data.EXCLUDE,
            *(FOLDER / f'{k}-{s}.npz' for s in data.SEEDS for k in ('raw', 'clean', 'repeat')),
        ]
    )


def prepare(run):
    prior.prepare(run)
    need(sha(MANIFEST) == RECIPE['manifest'], 'Manifest drift')
    meta = read(MANIFEST)
    need(
        sha(data.__file__) == meta['sampler']
        and sha(data.EXCLUDE) == data.EXCLUSION_HASH
        and sha(ANSWERS) == meta['answers']
        and sha(QUESTIONS) == meta['questions'],
        'Preparation mismatch',
    )
    for s in data.SEEDS:
        for name, info in meta['seeds'][str(s)]['files'].items():
            need(sha(FOLDER / f'{name}-{s}.npz') == info['sha256'], 'Changed batches')
        need(validate(s) == dict(option=1600, span=640, language=480, fact=480), 'Schedule mismatch')
    return dict(
        development=1021,
        recall=288,
        raw=meta['raw'],
        clean=meta['clean'],
        filters=meta['filters'],
        seeds=meta['seeds'],
    )


def rate(step):
    fraction = max(0, (step - 100) / (RECIPE['updates'] - 100))
    return RECIPE['peak'] * min(1, step / 100) * (0.55 + 0.45 * math.cos(math.pi * fraction))


def check_fit(folder, result, losses):
    path = folder / 'model.safetensors'
    log = folder / 'steps.jsonl'
    need(
        sha(path) == result['weights']
        and sha(log) == result['steps']
        and prior.check_endpoint(path, True) == result['trainable'] == prior.trainable('frozen'),
        'Endpoint mismatch',
    )
    counts = defaultdict(Counter)
    tokens = targets = 0
    elapsed = 0
    for i, (line, (task, x, _, n, t, slot)) in enumerate(
        zip(log.read_bytes().splitlines(), batches(folder.name, losses), strict=True), 1
    ):
        row = json.loads(line)
        tokens += n
        targets += t
        need(
            row['step'] == i
            and row['batch'] == slot
            and row['task'] == task
            and row['lr'] == rate(i)
            and row['tokens'] == tokens
            and row['targets'] == targets
            and elapsed < row['seconds']
            and math.isfinite(row['loss'])
            and 0 <= row['norm'] < math.inf,
            'Update mismatch',
        )
        elapsed = row['seconds']
        counts[task].update(steps=1, examples=len(x), tokens=n, targets=t, clipped=int(row['norm'] > 1))
    need(elapsed == result['train_seconds'] and i == data.UPDATES, 'Incomplete updates')
    return dict(
        counts=counts, tokens=tokens, targets=targets, positions_per_second=round(tokens / elapsed, 2)
    )


def score_recall(path, meta):
    rows, elapsed = outputs(path, 288, meta)
    answers = read(ANSWERS)
    need(
        all(
            r['method'] == 'causal'
            and r['generated_tokens'] <= 16
            and (r['generated_tokens'] == 16) == (r['stop_reason'] == 'token_limit')
            for r in rows
        ),
        'Recall format',
    )
    hits = [
        int(r['stop_reason'] == 'complete' and normalized(r['generated']) == normalized(a))
        for r, a in zip(rows, answers, strict=True)
    ]
    return dict(
        exposed=sum(hits[:96]),
        omitted=sum(hits[96:192]),
        instruction=sum(hits[192:]),
        limited=sum(r['stop_reason'] == 'token_limit' for r in rows),
        seconds=round(elapsed, 4),
    )


def training_difficulty(run, report):
    need(sha(run / 'difficulty.json') == report['difficulty'], 'Difficulty drift')
    losses = read(run / 'difficulty.json')
    summary = {}
    for s in data.SEEDS:
        tasks = data.schedule(s)
        vals = losses[str(s)]
        perm = order(tasks, vals)
        lookup = dict(zip([i for i, t in enumerate(tasks) if t == 'option'], vals, strict=True))
        moved = sum(i != j for i, j in enumerate(perm))
        ranked = [lookup[j] for j in perm if j in lookup]
        summary[str(s)] = dict(moved=moved)
        summary[str(s)]['loss_by_quarter'] = [
            round(sum(v for i, v in enumerate(ranked) if (i % 200) // 50 == q) / 400, 5) for q in range(4)
        ]
    return losses, summary


def comparisons(dev, control, hits, metrics):
    sources = [t['source'] for t, _ in dev]
    choices = [i for i, r in enumerate(control) if r['method'] == 'option']
    paired = {}
    for name in ARMS:
        kind = name[:-1]
        for base in ['start'] if kind == 'raw' else ['start', CONTROL[kind] + name[-1]]:
            a, b = hits[base], hits[name]
            paired[name + '_vs_' + base] = dict(
                overall=delta(sources, a, b),
                choices=delta(*[[v[j] for j in choices] for v in (sources, a, b)]),
                retained=prior.retained(metrics[name], metrics[base]),
            )
    return paired


def report(run, plan, timings):
    info = read(run / 'results.json')
    results = info['fits']
    need(
        read(run / 'status.json')['deadline'] <= END
        and set(results) == set(ARMS)
        and timings['learning']['observed_training_steps'] == len(ARMS) * data.UPDATES,
        'Incomplete training',
    )
    losses, summary = training_difficulty(run, info)
    dev = development()
    scorer = legacy_scorer()
    control = baseline()
    stats, base = breadth(dev, control, scorer)
    need(stats['correct'] == 434, 'Changed start')
    hits = {'start': base}
    metrics = {'start': dict(**stats, by_route=routes(control, base))}
    recall = {'start': score_recall(run / 'recall.jsonl', info['start'])}
    for name in ARMS:
        item = results[name]
        training = check_fit(run / name, item, losses[str(data.SEEDS[int(name[-1]) - 1])])
        rows, elapsed = outputs(run / name / 'development.jsonl', 1021, item['dev'])
        need(all(a['method'] == b['method'] for a, b in zip(control, rows, strict=True)), 'Routing drift')
        stats, hits[name] = breadth(dev, rows, scorer)
        metrics[name] = dict(
            **stats, by_route=routes(rows, hits[name]), training=training, inference_seconds=round(elapsed, 4)
        )
        recall[name] = score_recall(run / name / 'recall.jsonl', item['recall'])
    return dict(
        coverage=plan['coverage'],
        training=results,
        difficulty=summary,
        recall=recall,
        metrics=metrics,
        paired=comparisons(dev, control, hits, metrics),
    )
