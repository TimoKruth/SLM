"""Audit complementary supervised memories and their abstention controls."""

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import normalized
from screening.prepare import need
from tools.screen_report import read

from . import answer_memory as head
from . import cpu_reserve
from . import study_acquisition as previous
from .study_acquisition import FACTS, data, half, questions
from .study_blind import delta
from .study_day import END
from .study_recall import fact_dev

RUN = ROOT / 'runs/memory-2026-12-31'
REPORTS = ROOT / 'reports/memory-2026-12-31'
RECIPE = dict(
    phases=['memory'],
    seconds=900,
    cutoff=END,
    device='cpu',
    facts=previous.RECIPE['facts'],
    base=previous.RECIPE['base'],
    ridge=head.RIDGE,
    minimum=head.MIN_SCORE,
    lead=head.MIN_LEAD,
    arms=list(head.ARMS),
)
SWAP = dict(author='director', director='author', composer='director', country='year', year='country')


def worker(phase):
    return 'fastcycle.memory_worker'


def inputs(run):
    return previous.inputs(run) + [
        REPORTS / 'PROTOCOL.md',
        ROOT / 'reports/binding-cpu-2026-12-31/PROTOCOL.md',
        *(
            ROOT / 'fastcycle' / f'{k}.py'
            for k in (
                'study_acquisition',
                'study_day',
                'study_binding',
                'binding_data',
                'power_budget',
                'answer_memory',
                'memory_worker',
                'memory_launch',
                'cpu_reserve',
                'supervised',
                'campaign',
            )
        ),
    ]


def edit(row):
    q = row['questions'][0]
    kind = row['kind']
    prefix = data.RULES[kind][0]
    need(q.casefold().startswith(prefix.casefold()), 'Unexpected relation')
    return data.HEADERS[0] + data.RULES[SWAP[kind]][0] + q[len(prefix) :]


def training(rows):
    prompts = [q for row in rows for q in data.frames(row, False)[:4]]
    return prompts, np.repeat(np.arange(len(rows)), 4)


def probes(rows):
    return questions(rows) + [edit(r) for r in rows] + [t['prompt'] for t, _ in fact_dev()[1]]


def prepare(run):
    need(run == RUN and sha(FACTS) == RECIPE['facts'], 'Wrong study or cohort')
    rows = read(FACTS)
    n = len(rows)
    prompts = probes(rows)
    need(n == len({normalized(r['answer']) for r in rows}) == 192 and len(prompts) == 990, 'Inventory drift')
    train = {normalized(q) for q in training(rows)[0]}
    need(len(train) == 768 and train.isdisjoint(map(normalized, prompts[n:])), 'Unexpected prompt overlap')
    return dict(classes=96, training=384, test=len(prompts), relations=n, development=30, halves=2)


def summarize(rows, all_scores):
    n = len(rows)
    arms = {}
    primary = {}
    for arm in head.ARMS:
        decisions = {}
        dev = {}
        for fold in 'ab':
            scores = all_scores[fold][arm]
            need(scores.shape == (5 * n + 30, n // 2), 'Incomplete memory decisions')
            win, take = head.decide(scores)
            decisions[fold] = (win, take)
            dev[fold] = int(take[5 * n :].sum())
        result = dict(development_accepted=dev)
        for side in ('taught', 'omitted'):
            counts = {}
            for j, form in enumerate((*data.PROBES, 'relation')):
                if side == 'omitted' and form == 'relation':
                    continue
                accepted, correct, forced = [], [], []
                for i, row in enumerate(rows):
                    fold = 'ab'[int((i >= n // 2) != (side == 'omitted'))]
                    win, take = decisions[fold]
                    k = j * n + i
                    source = half(rows, fold)[win[k]]
                    match = normalized(source['answer']) == normalized(row['answer'])
                    accepted.append(int(take[k]))
                    forced.append(int(match))
                    correct.append(int(match and take[k]))
                if form == 'relation':
                    result['relation'] = dict(accepted=sum(accepted), reused=sum(correct))
                else:
                    counts[form] = dict(accepted=sum(accepted), correct=sum(correct), forced=sum(forced))
                if form == 'joint' and side == 'taught':
                    primary[arm] = correct
            result[side] = counts
        arms[arm] = result
    paired = {
        k: delta([r['kind'] for r in rows], primary['words'], primary[k]) for k in ('shared', 'combined')
    }
    a = paired['combined']
    b = arms['combined']
    gate = (
        a['candidate'] >= a['baseline'] + 5
        and a['interval_pp'][0] > 0
        and b['omitted']['joint']['accepted'] <= n * 0.05
        and b['relation']['accepted'] <= n * 0.10
    )
    return dict(arms=arms, paired=paired, promising=gate)


def report(run, plan, timings):
    stats = read(run / 'results.json')
    rows = read(FACTS)
    prompts = probes(rows)
    scores = {}
    files = {'probes.npy', *(f'{name}-{fold}.npz' for fold in 'ab' for name in ('fit', 'scores', 'train'))}
    need(stats['files'] == {name: sha(run / name) for name in files}, 'Changed memory artifact')
    features = np.load(run / 'probes.npy', allow_pickle=False)
    need(features.shape == (990, 768) and np.isfinite(features).all(), 'Bad probe features')
    for fold in 'ab':
        qs, labels = training(half(rows, fold))
        with np.load(run / f'train-{fold}.npz', allow_pickle=False) as train:
            h = train['hidden']
            need(h.shape == (384, 768) and np.isfinite(h).all(), 'Bad training features')
        with np.load(run / f'fit-{fold}.npz', allow_pickle=False) as fit:
            state = dict(fit)
        head.verify(qs, h, labels, 96, state)
        with np.load(run / f'scores-{fold}.npz', allow_pickle=False) as saved:
            scores[fold] = dict(saved)
        for name, expected in head.predict(prompts, features, state).items():
            actual = scores[fold][name]
            need(
                actual.shape == expected.shape
                and np.allclose(actual, expected, rtol=0, atol=1e-9)
                and all(
                    np.array_equal(a, b)
                    for a, b in zip(head.decide(expected), head.decide(actual), strict=True)
                ),
                'Memory decisions changed',
            )
    return dict(
        coverage=plan['coverage'],
        device=stats['device'],
        battery=cpu_reserve.audit(run, stats, END),
        stages=stats['stages'],
        sizes=stats['sizes'],
        **summarize(rows, scores),
    )
