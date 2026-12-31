"""Two separate comparisons of answer positions on previously practiced facts."""

import math
import sys
from statistics import median

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import cpu_reserve, paired_audit, position_head
from . import study_neighbors as neighbors
from . import study_weighting as authors
from .study_weighting import END as END
from .study_weighting import batches as batches
from .study_weighting import counts, data, half, parent
from .study_weighting import prompt as prompt
from .study_weighting import rate as rate

PHASE = 'position'
RUN = ROOT / 'runs/position-2026-12-31'
REPORTS = ROOT / 'reports/position-2026-12-31'
SETS = {'authors': authors, 'neighbors': neighbors}
IDS = {'authors': '1234', 'neighbors': '5678'}
KINDS = ['base', 'position']
SEEDS = list(range(311271, 311279))
ARMS = [
    f'{kind}-{fold}{i}'
    for i in '12345678'
    for fold in ('ab' if int(i) % 2 else 'ba')
    for kind in (KINDS if int(i) % 2 else reversed(KINDS))
]
TOTAL = 384 * len(ARMS)
RECIPE = dict(authors.RECIPE, arms=ARMS, phases=[PHASE], seconds=3300, seeds=SEEDS)


def worker(phase):
    return 'fastcycle.position_worker'


def inputs(run):
    return neighbors.inputs(neighbors.RUN) + [
        REPORTS / 'PROTOCOL.md',
        *(
            p
            for module in SETS.values()
            for p in (module.RUN / 'plan.json', module.REPORTS / 'aggregate.json')
        ),
        *(
            ROOT / 'fastcycle' / f'{k}.py'
            for k in ('study_neighbors', 'position_head', 'position_worker', 'position_launch')
        ),
    ]


def names(key):
    return [n for n in ARMS if n[-1] in IDS[key]]


def spec(name):
    need(name in ARMS, 'Unknown arm')
    return SEEDS[int(name[-1]) - 1], name[-2], True, name.startswith('position-')


def prepare(run):
    need(run == RUN, 'Wrong directory')
    tok = load_tokenizer(parent())
    sets = {}
    for key, module in SETS.items():
        plan = read(module.RUN / 'plan.json')
        need(
            read(module.RUN / 'status.json')['status'] == 'completed'
            and sha(module.RUN / 'plan.json') == read(module.REPORTS / 'aggregate.json')['plan_sha256']
            and sha(module.COHORT) == plan['inputs'][str(module.COHORT)],
            'Prior run drift',
        )
        rows = read(module.COHORT)
        authors.screen(rows)
        halves = {f: data.validate(tok, half(rows, f)) for f in 'ab'}
        need(halves == plan['coverage']['halves'], 'Changed packing')
        sets[key] = dict(
            halves=halves,
            records=192,
            updates=384 * len(names(key)),
            probes=1152,
            checked=12 * 8 * len(names(key)),
        )
    return dict(sets=sets, updates=TOTAL)


def decision(scores, ids):
    stops = {}
    changes = {k: [] for k in ('pairs', 'correct', 'other')}
    for i in ids:
        a, b = [scores[k + i] for k in KINDS]
        for k in changes:
            changes[k].append(b['taught']['changed'][k] - a['taught']['changed'][k])
        for k in KINDS:
            stops[k + i] = {
                side: sum(v['cutoffs'] for v in group.values()) for side, group in scores[k + i].items()
            }
    reductions = [sum(stops['base' + i].values()) - sum(stops['position' + i].values()) for i in ids]
    wins = sum(r > 0 for r in reductions)
    losses = sum(r < 0 for r in reductions)
    n = wins + losses
    probability = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(wins, losses) + 1)) / 2**n)
    gate = (
        wins >= 3
        and median(changes['pairs']) >= 0
        and median(changes['correct']) >= 0
        and sum(changes['other']) <= 0
    )
    return dict(
        stops=stops, wins=wins, losses=losses, sign_probability=probability, changes=changes, passed=gate
    )


def cohort(run, key, tok, info):
    from types import SimpleNamespace

    group = run / key
    rows = read(SETS[key].COHORT)
    ids = IDS[key]
    arms = names(key)
    fits = {k: info['fits'][k] for k in arms}
    setup = info['setup'][key]
    records, cache = paired_audit.replay(group, tok, dict(responses=info['responses'][key]), arms)
    layouts = {}
    for fold in 'ab':
        path = group / (fold + '.npy')
        facts = half(rows, fold)
        need(
            sha(path) == setup[fold]['frequencies']
            and np.array_equal(np.load(path, allow_pickle=False), counts(tok, facts)),
            'Frequency drift',
        )
        layouts[fold] = data.layout(tok, facts)[0]
    metrics, primary = {}, {}
    for name in arms:
        _, fold, _, _ = spec(name)
        m = dict(
            training=paired_audit.trace(
                sys.modules[__name__], run / name, fits[name], layouts[fold], half(rows, fold)
            )
        )
        offset = 0
        for f in 'ab':
            side = 'taught' if f == fold else 'omitted'
            m[side] = {}
            for form in data.FORMS:
                m[side][form], pairs = data.score(records[name][offset : offset + 192], half(rows, f), form)
                if side == 'taught' and form == 'changed':
                    primary[name] = pairs
                offset += 192
        metrics[name] = m
    replay = paired_audit.analyze(SimpleNamespace(IDS=ids, KINDS=KINDS, data=data), fits, metrics, primary)
    return dict(
        training=fits,
        metrics=metrics,
        setup=setup,
        cache=cache,
        **{k: replay[k] for k in ('paired', 'routing', 'scores')},
        **decision(replay['scores'], ids),
    )


def report(run, plan, timings):
    info = read(run / 'results.json')
    need(
        set(info['fits']) == set(ARMS)
        and timings[PHASE]['observed_training_steps'] == TOTAL
        and np.array_equal(np.load(run / 'signs.npy', allow_pickle=False), position_head.signs())
        and sha(run / 'signs.npy') == info['signs'],
        'Missing fit or changed sign table',
    )
    tok = load_tokenizer(parent())
    groups = {key: cohort(run, key, tok, info) for key in SETS}
    return dict(
        device=info['device'],
        coverage=plan['coverage'],
        sets=groups,
        battery=cpu_reserve.audit(run, info, END),
        promising=all(g['passed'] for g in groups.values()),
    )
