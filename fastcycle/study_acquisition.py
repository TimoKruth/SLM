"""Crossed acquisition and spacing study with complementary omissions."""

import json
import math
from collections import Counter

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import legacy_scorer, normalized
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import acquisition_data as data
from . import study_cache as cache
from . import study_recall as prior
from .adapter_panel import PREVIOUS, SUITE
from .evening_panel import GAP
from .gap_panel import BLIND
from .retired_panels import REQUESTS
from .study_blind import delta
from .study_compact import outputs
from .study_grounding_eval import breadth
from .study_joint import parent

FACTS = ROOT / 'runs/acquisition-input-2026-12-30/facts.json'
REPORTS = ROOT / 'reports/acquisition-2026-12-30'
CONDITIONS = ['plain-spaced', 'plain-cluster', 'rewrite-cluster', 'rewrite-spaced']
ARMS = [
    f'{kind}-{fold}{seed}'
    for seed in '12'
    for fold in ('ab' if seed == '1' else 'ba')
    for kind in (CONDITIONS if seed == '1' else reversed(CONDITIONS))
]
TOTAL = data.STEPS * len(ARMS)
RECIPE = dict(
    arms=ARMS,
    seeds=data.SEEDS,
    seconds=1200,
    phases=['acquisition'],
    updates=data.STEPS,
    parameters=712704,
    rank=16,
    depth=6,
    peak=3e-4,
    base=prior.first.gap.BASE,
    facts='317a4f15da070de50b1bd4ae66c2d3c569c97e4b1a1ea7158b952e7ac04c9ad9',
)


def worker(phase):
    return 'fastcycle.acquisition_worker'


def inputs(run):
    return cache.inputs(run) + [
        FACTS,
        REPORTS / 'PROTOCOL.md',
        GAP,
        BLIND,
        PREVIOUS,
        SUITE,
        REQUESTS,
        *(
            ROOT / 'fastcycle' / f'{name}.py'
            for name in (
                'study_cache',
                'retired_panels',
                'gap_panel',
                'evening_panel',
                'acquisition_data',
                'acquisition_worker',
            )
        ),
    ]


def spec(name):
    need(name in ARMS, 'Invalid acquisition arm')
    return data.SEEDS[int(name[-1]) - 1], name[-2], name.startswith('rewrite'), '-cluster-' in name


def rate(i):
    frac = max(0, (i - 24) / (data.STEPS - 24))
    return RECIPE['peak'] * min(1, i / 24) * (0.55 + 0.45 * math.cos(math.pi * frac))


def half(rows, fold):
    need(fold in ('a', 'b') and len(rows) == 2 * data.SIZE, 'Invalid split')
    return rows[: data.SIZE] if fold == 'a' else rows[data.SIZE :]


def questions(rows):
    return [data.probes(r)[i] for i in range(len(data.PROBES)) for r in rows]


def prepare(run):
    prior.first.prepare(run)
    need(sha(FACTS) == RECIPE['facts'], 'Changed cohort')
    rows = read(FACTS)
    need(rows == data.select(), 'Could not reproduce selection')
    tok = load_tokenizer(parent())
    counts = Counter(r['kind'] for r in half(rows, 'a'))
    need(counts == Counter(r['kind'] for r in half(rows, 'b')), 'Unbalanced halves')
    for fold in ('a', 'b'):
        sample = half(rows, fold)
        a, b = [data.pack(tok, sample, flag) for flag in (False, True)]
        need(np.array_equal(a[0][a[1] > 0], b[0][b[1] > 0]), 'Supervision changed')
        trained = {normalized(q) for row in sample for q in data.frames(row, True)}
        need(trained.isdisjoint(map(normalized, questions(rows)[2 * data.SIZE :])), 'Test formulation leaked')
    gaps = [data.validate(*[list(data.schedule(seed, c)) for c in (False, True)]) for seed in data.SEEDS]
    return dict(
        by_half=counts,
        probe=len(questions(rows)),
        development=len(prior.fact_dev()[0]),
        updates=TOTAL,
        median_gap=gaps,
        window=data.WINDOW,
        draws=8 * data.STEPS,
    )


def trace(folder, item, packed):
    seed, _, _, cluster = spec(folder.name)
    path = folder / 'adapter.safetensors'
    log = folder / 'steps.jsonl'
    need(sha(path) == item['weights'] and sha(log) == item['steps'], 'Changed endpoint')
    cache.tensors(path)
    elapsed = item['build_seconds']
    need(
        0 < elapsed < item['train_seconds']
        and item['peak_mib'] > 0
        and item['cache_bytes'] == 8 * data.SIZE * (data.WIDTH - 1) * 768 * 4,
        'Invalid cache',
    )
    tokens = targets = 0
    steps = []
    for i, (line, (f, idx)) in enumerate(
        zip(log.read_bytes().splitlines(), data.schedule(seed, cluster), strict=True), 1
    ):
        row = json.loads(line)
        x, y = [a[f, list(idx)] for a in packed]
        tokens += int(np.count_nonzero(x[:, 1:]))
        targets += int(y.sum())
        need(
            row['step'] == i
            and row['frame'] == f
            and row['indices'] == list(idx)
            and row['lr'] == rate(i)
            and row['tokens'] == tokens
            and row['targets'] == targets
            and math.isfinite(row['loss'])
            and 0 <= row['norm'] < math.inf
            and elapsed < row['seconds'] <= item['train_seconds'],
            'Bad training trace',
        )
        elapsed = row['seconds']
        steps.append((row['frame'], tuple(row['indices'])))
    need(len(steps) == data.STEPS, 'Missing updates')
    return steps, dict(tokens=tokens, targets=targets)


def hits(rows, answers):
    n = len(answers)
    need(
        n == 2 * data.SIZE
        and len(rows) == 4 * n
        and all(
            r['method'] == 'causal'
            and 0 <= r['generated_tokens'] <= 16
            and (r['generated_tokens'] == 16) == (r['stop_reason'] == 'token_limit')
            for r in rows
        ),
        'Bad factual probe',
    )
    successes = [
        int(r['stop_reason'] == 'complete' and normalized(r['generated']) == normalized(y))
        for r, y in zip(rows, answers * 4, strict=True)
    ]
    by = {k: successes[j * n : (j + 1) * n] for j, k in enumerate(data.PROBES)}
    by['all_four'] = [int(all(v)) for v in zip(*by.values(), strict=True)]
    return by


def combine(a, b):
    # Align both arms to the same original item order. Never choose by correctness.
    n = data.SIZE
    need(
        a.keys() == b.keys() and all(len(v) == 2 * n for v in [*a.values(), *b.values()]), 'Unpaired answers'
    )
    return {k: a[k][:n] + b[k][n:] for k in a}


def analyze(success, types):
    scores = {'start': {k: sum(v) for k, v in success['start'].items()}}
    paired = {}
    for i in '12':
        for name in CONDITIONS:
            a, b = [success[f'{name}-{fold}{i}'] for fold in 'ab']
            taught, omitted = combine(a, b), combine(b, a)
            key = name + i
            scores[key] = {
                side: {k: sum(v) for k, v in table.items()}
                for side, table in [('taught', taught), ('omitted', omitted)]
            }
            scores[key]['by_type'] = {
                kind: sum(h for t, h in zip(types, taught['joint'], strict=True) if t == kind)
                for kind in data.RULES
            }
            paired[key + '_vs_omitted'] = delta(types, omitted['joint'], taught['joint'])
        for before, after in [(0, 3), (1, 2), (1, 0), (2, 3)]:
            x, y = CONDITIONS[before], CONDITIONS[after]
            u, v = [combine(success[f'{name}-a{i}'], success[f'{name}-b{i}']) for name in (x, y)]
            paired[y + i + '_vs_' + x + i] = delta(types, u['joint'], v['joint'])
    return scores, paired


def report(run, plan, timings):
    results = read(run / 'results.json')
    need(
        set(results) == {'start', *ARMS} and timings['acquisition']['observed_training_steps'] == TOTAL,
        'Incomplete study',
    )
    rows = read(FACTS)
    tok = load_tokenizer(parent())
    scorer = legacy_scorer()
    dev = prior.fact_dev()[1]
    expected = [r['answer'] for r in rows]
    metrics, success, logs = {}, {}, {}
    for k, item in results.items():
        folder = run / k
        records, t = outputs(folder / 'probe.jsonl', len(questions(rows)), item['probe'])
        success[k] = hits(records, expected)
        answers, dt = outputs(folder / 'development.jsonl', 30, item['dev'])
        need(all(r['method'] == 'causal' for r in answers), 'Changed route')
        score = breadth(dev, answers, scorer)[0]['correct']
        metrics[k] = dict(
            development_facts=score,
            development_seconds=round(dt, 4),
            development_cutoffs=sum(r['stop_reason'] == 'token_limit' for r in answers),
            probe_seconds=round(t, 4),
            cutoffs=sum(r['stop_reason'] == 'token_limit' for r in records),
        )
        if k != 'start':
            _, fold, augment, _ = spec(k)
            logs[k], metrics[k]['training'] = trace(folder, item, data.pack(tok, half(rows, fold), augment))
    for i in '12':
        for fold in 'ab':
            for kind in ('plain', 'rewrite'):
                a, b = [f'{kind}-{mode}-{fold}{i}' for mode in ('spaced', 'cluster')]
                need(
                    data.validate(logs[a], logs[b]) == plan['coverage']['median_gap'][int(i) - 1]
                    and metrics[a]['training'] == metrics[b]['training'],
                    'Spacing exposure changed',
                )
    scores, paired = analyze(success, [r['kind'] for r in rows])
    return dict(coverage=plan['coverage'], training=results, metrics=metrics, scores=scores, paired=paired)
