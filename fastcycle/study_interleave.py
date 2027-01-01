"""Fresh control and mixed-loss conditions on an identical question stream."""

import math
from types import SimpleNamespace

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import normalized
from screening.prepare import need
from slm.artifacts import load_tokenizer, validate_weights
from tools.screen_report import check_weights, read

from . import interleave_data as data
from . import study_clues as prior
from .run import inputs as freeze

RUN = ROOT / 'runs/interleave-2027-01-01'
REPORT = ROOT / 'reports/interleave-2027-01-01'
PHASE = 'interleave'
ARMS = {
    f'{kind}-{i}': (kind, seed)
    for i, seed in enumerate(data.SEEDS, 1)
    for kind in (('control', 'mixed') if i % 2 else ('mixed', 'control'))
}
RECIPE = dict(prior.RECIPE, phases=[PHASE], arms=list(ARMS), seeds=data.SEEDS, updates=data.EXTRA // 4)


def fixed(run):
    need(run == RUN and run.resolve() == run, 'Invalid directory')
    return [
        *prior.fixed(prior.RUN),
        prior.RUN / 'training.json',
        prior.RUN / 'retire.json',
        prior.REPORT / 'preparation.json',
        REPORT / 'PROTOCOL.md',
        *(
            ROOT / 'fastcycle' / (name + '.py')
            for name in ('study_clues', 'retired_clues', 'interleave_data', 'interleave_worker')
        ),
    ]


def inputs(run):
    return [*fixed(run), *(run / (name + '.json') for name in prior.FILES)]


def worker(phase):
    need(phase == PHASE, 'Invalid phase')
    return 'fastcycle.interleave_worker'


def prepare(run):
    f = prior.parent()
    check_weights(f.weights)
    need(sha(f.weights) == RECIPE['base'] and validate_weights(f) == 97536768, 'Unexpected parent')
    policy = SimpleNamespace(__file__=__file__, inputs=fixed)
    lock = freeze(policy, run)
    tok = load_tokenizer(f)
    files, coverage = data.draw(tok)
    data.pack(tok, files['training'])
    for name, obj in dict(**files, lock=lock).items():
        write(run / (name + '.json'), obj)
    need(lock == freeze(policy, run), 'Changed inputs during draw')
    return coverage


def rate(i):
    frac = max(0, (i - 32) / (RECIPE['updates'] - 32))
    return RECIPE['peak'] * min(1, i / 32) * (0.55 + 0.45 * math.cos(math.pi * frac))


def summarize(journals, labels, training):
    n = data.SIZE
    need(
        set(journals) == {'parent', *ARMS}
        and len(labels) == 3 * n + data.DEV
        and labels[:n] == labels[n : 2 * n] == labels[2 * n : 3 * n],
        'Incomplete panel',
    )
    key = data.base.key
    practiced = set(map(key, labels[:n]))
    background = {key(a) for _, a in training[2 * n :]}
    need(
        len(practiced) == n
        and len(background) == data.EXTRA
        and practiced.isdisjoint(background)
        and (practiced | background).isdisjoint(map(key, labels[3 * n :])),
        'Answer overlap',
    )
    scores = {}
    collisions = {}
    for name, rows in journals.items():
        need(len(rows) == len(labels), 'Incomplete journal')
        scores[name] = {}
        for i, panel in enumerate(data.PANELS):
            end = (i + 1) * n if i < 3 else len(labels)
            batch = rows[i * n : end]
            need(
                all(type(r['tokens']) is int and 0 <= r['tokens'] <= RECIPE['limit'] for r in batch),
                'Invalid length',
            )
            stops = [r['tokens'] == RECIPE['limit'] for r in batch]
            words = [key(r['text']) for r in batch]
            hits = sum(
                not cutoff and normalized(r['text']) == normalized(a)
                for cutoff, r, a in zip(stops, batch, labels[i * n : end], strict=True)
            )
            scores[name][panel] = dict(
                correct=hits,
                cutoffs=sum(stops),
                practiced=sum(w in practiced for w in words),
                background=sum(w in background for w in words),
            )
            if panel == 'development':
                collisions[name] = [int(w in practiced or w in background) for w in words]
    delta = prior.compare(
        *[[collisions[f'{kind}-{i}'] for i in range(1, 4)] for kind in ('control', 'mixed')]
    )

    def total(kind, panel, field='correct'):
        return sum(scores[f'{kind}-{i}'][panel][field] for i in range(1, 4))

    gates = dict(
        interval=delta['interval_pp'][1] < 0,
        consistent=max(delta['net_by_seed']) < 0,
        development=total('mixed', 'development') >= 3 * scores['parent']['development']['correct'],
        stops=sum(total('mixed', p, 'cutoffs') - total('control', p, 'cutoffs') for p in data.PANELS) <= 6,
        **{p: total('mixed', p) >= total('control', p) - 6 for p in data.PANELS[:3]},
    )
    return dict(scores=scores, collisions=delta, gates=gates, advance=all(gates.values()))


def score(run, plan, digest):
    lock = read(run / 'locked.json')
    need(lock['plan'] == digest and set(lock['journals']) == {'parent', *ARMS}, 'Not sealed')
    journals = {}
    for name, h in lock['journals'].items():
        path = run / name / 'answers.json'
        need(sha(path) == h, 'Changed journal')
        journals[name] = read(path)
    for name in prior.FILES:
        path = run / (name + '.json')
        need(sha(path) == plan['inputs'][str(path)], 'Changed cohort')
    return summarize(journals, read(run / 'labels.json'), read(run / 'training.json'))
