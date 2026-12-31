"""Factorial development comparison on the previously spent author pairs."""

import sys

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import normalized
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import field_weights, paired_audit, retired_external, retired_panels
from . import study_scale as scale
from .learning_data import FACT_HEADER
from .long_panel import grams
from .replication_panel import body_key
from .study_readout import prompt as prompt
from .study_scale import COHORT, data, half, parent
from .study_scale import batches as batches
from .study_scale import rate as rate

END = scale.END
PHASE = 'weighting'
RUN = ROOT / 'runs/weighting-2026-12-31'
REPORTS = ROOT / 'reports/weighting-2026-12-31'
KINDS = ['base', 'rare', 'double', 'both']
IDS = '123456'
SEEDS = list(range(311251, 311257))
ARMS = [
    f'{kind}-{fold}{i}'
    for i in IDS
    for fold in ('ab' if int(i) % 2 else 'ba')
    for kind in (KINDS if int(i) % 2 else reversed(KINDS))
]
TOTAL = 384 * len(ARMS)
RECIPE = dict(scale.RECIPE, arms=ARMS, phases=[PHASE], seconds=7200, seeds=SEEDS)


def worker(phase):
    return 'fastcycle.weighting_worker'


def inputs(run):
    return scale.inputs(scale.RUN) + [
        scale.RUN / 'plan.json',
        scale.REPORTS / 'aggregate.json',
        retired_external.REQUESTS,
        REPORTS / 'PROTOCOL.md',
        *(
            ROOT / 'fastcycle' / f'{k}.py'
            for k in (
                'study_scale',
                'field_weights',
                'paired_engine',
                'paired_audit',
                'weighting_worker',
                'weighting_launch',
                'retired_external',
            )
        ),
    ]


def spec(name):
    need(name in ARMS, 'Unknown arm')
    kind = name.split('-')[0]
    return SEEDS[int(name[-1]) - 1], name[-2], kind in ('rare', 'both'), kind in ('double', 'both')


def key(name):
    _, fold, rare, _ = spec(name)
    return fold if rare else None


def counts(tok, rows):
    return field_weights.frequencies(tok, [r['questions'][0] for r in rows])


def screen(rows):
    groups, prompts, bodies = retired_panels.exclusions()
    blocked = retired_external.exclusions()
    for r in rows:
        need(r['group'] not in groups, 'Retired training group')
        for q in r['questions']:
            for p in (q, FACT_HEADER + q):
                need(
                    normalized(p) not in prompts
                    and body_key(p) not in bodies
                    and blocked.isdisjoint(grams(p)),
                    'Retired prompt',
                )
    for f in 'ab':
        for req, _ in data.training(half(rows, f)):
            p = req.text()
            need(
                normalized(p) not in prompts and body_key(p) not in bodies and blocked.isdisjoint(grams(p)),
                'Retired pair',
            )


def prepare(run):
    plan = read(scale.RUN / 'plan.json')
    need(
        run == RUN
        and sha(scale.RUN / 'plan.json') == read(scale.REPORTS / 'aggregate.json')['plan_sha256']
        and plan['inputs'][str(COHORT)] == sha(COHORT),
        'Prior cohort drift',
    )
    rows = read(COHORT)
    screen(rows)
    tok = load_tokenizer(parent())
    halves = {f: data.validate(tok, half(rows, f)) for f in 'ab'}
    need(halves == plan['coverage']['halves'], 'Changed packing')
    return dict(halves=halves, records=len(rows), updates=TOTAL, probes=1152, checked=12 * 8 * len(ARMS))


def report(run, plan, timings):
    return paired_audit.report(sys.modules[__name__], run, plan, timings)
