"""Replicate two question readouts on separate training facts with similar distractors."""

import sys

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import write
from screening.prepare import need
from slm.artifacts import load_tokenizer

from . import neighbor_pool, paired_audit
from . import study_weighting as prior
from .study_weighting import END as END
from .study_weighting import batches as batches
from .study_weighting import counts as counts
from .study_weighting import data, half, parent
from .study_weighting import prompt as prompt
from .study_weighting import rate as rate

PHASE = 'neighbors'
RUN = ROOT / 'runs/neighbors-2026-12-31'
REPORTS = ROOT / 'reports/neighbors-2026-12-31'
COHORT = RUN / 'cohort.json'
KINDS = ['base', 'both']
IDS = '123456'
SEEDS = list(range(311261, 311267))
ARMS = [
    f'{kind}-{fold}{i}'
    for i in IDS
    for fold in ('ab' if int(i) % 2 else 'ba')
    for kind in (KINDS if int(i) % 2 else reversed(KINDS))
]
TOTAL = 384 * len(ARMS)
RECIPE = dict(prior.RECIPE, arms=ARMS, phases=[PHASE], seconds=3600, seeds=SEEDS)


def worker(phase):
    return 'fastcycle.neighbors_worker'


def inputs(run):
    return prior.inputs(prior.RUN) + [
        COHORT,
        REPORTS / 'PROTOCOL.md',
        *(
            ROOT / 'fastcycle' / f'{k}.py'
            for k in ('study_weighting', 'neighbor_pool', 'neighbors_worker', 'neighbors_launch')
        ),
    ]


def spec(name):
    need(name in ARMS, 'Unknown arm')
    both = name.startswith('both-')
    return SEEDS[int(name[-1]) - 1], name[-2], both, both


def key(name):
    _, fold, rare, _ = spec(name)
    return fold if rare else None


def prepare(run):
    need(run == RUN, 'Wrong directory')
    tok = load_tokenizer(parent())
    rows, summary = neighbor_pool.select(neighbor_pool.pool(tok))
    write(COHORT, rows)
    prior.screen(rows)
    halves = {f: data.validate(tok, half(rows, f)) for f in 'ab'}
    return dict(
        halves=halves, records=len(rows), updates=TOTAL, probes=1152, checked=12 * 8 * len(ARMS), draw=summary
    )


def report(run, plan, timings):
    return paired_audit.report(sys.modules[__name__], run, plan, timings)
