"""One paired fact-composition experiment using a fresh subset of the training split."""

import json
import math

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import check_weights, read

from . import author_data as data
from . import cpu_reserve, fact_pool
from . import study_readout as previous
from .study_acquisition import half
from .study_blind import delta
from .study_readout import END, batches, outputs, parent, rate

RUN = ROOT / 'runs/author-pairs-2026-12-31'
REPORTS = ROOT / 'reports/author-pairs-2026-12-31'
KINDS = ['uniform', 'learned']
SEEDS = [311221, 311222]
ARMS = [
    f'{kind}-{fold}{i}'
    for i in '12'
    for fold in ('ab' if i == '1' else 'ba')
    for kind in (KINDS if i == '1' else reversed(KINDS))
]
TOTAL = 8 * 384
RECIPE = dict(
    arms=ARMS,
    phases=['authors'],
    seconds=3600,
    device='cpu',
    cutoff=END,
    updates=384,
    seeds=SEEDS,
    base=previous.RECIPE['base'],
    peak=0.003,
)


def worker(phase):
    return 'fastcycle.authors_worker'


def inputs(run):
    return previous.inputs(run) + [
        REPORTS / 'PROTOCOL.md',
        REPORTS / 'capacity.json',
        REPORTS / 'CAPACITY.md',
        run / 'cohort.json',
        *(
            ROOT / 'fastcycle' / f'{k}.py'
            for k in (
                'study_readout',
                'author_data',
                'author_head',
                'fact_pool',
                'authors_worker',
                'authors_launch',
            )
        ),
    ]


def spec(name):
    need(name in ARMS, 'Invalid pair fit')
    return SEEDS[int(name[-1]) - 1], name[-2], name.startswith('learned-')


def prepare(run):
    need(run == RUN, 'Wrong directory')
    pool = fact_pool.inventory()
    need(fact_pool.counts(pool) == read(REPORTS / 'capacity.json'), 'Training inventory changed')
    rows = data.select(pool['author'])
    tok = load_tokenizer(parent())
    halves = {fold: data.validate(tok, half(rows, fold)) for fold in 'ab'}
    write(run / 'cohort.json', rows)
    return dict(halves=halves, records=len(rows), updates=TOTAL, probes=1152)


def trace(folder, fit, packed, rows):
    seed, _, learned = spec(folder.name)
    path = folder / 'adapter.safetensors'
    log = folder / 'steps.jsonl'
    need(sha(path) == fit['weights'] and sha(log) == fit['steps'], 'Changed pair fit')
    check_weights(path)
    with path.open('rb') as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
    shapes = dict(left=[768, 464], right=[464, 768])
    if learned:
        shapes['gate'] = [768, 2]
    need({k: v['shape'] for k, v in header.items() if k != '__metadata__'} == shapes, 'Wrong fit dimensions')
    tokens = targets = 0
    elapsed = 0
    for i, (line, (frame, idx)) in enumerate(
        zip(log.read_bytes().splitlines(), batches.schedule(rows, seed, False), strict=True), 1
    ):
        slots = np.array(idx) + frame * 96
        tokens += int(packed[1][slots].sum() + np.count_nonzero(packed[-1][slots]))
        targets += int(np.count_nonzero(packed[-1][slots]))
        r = json.loads(line)
        need(
            r['step'] == i
            and r['frame'] == frame
            and r['indices'] == list(idx)
            and r['lr'] == rate(i)
            and r['tokens'] == tokens
            and r['targets'] == targets
            and math.isfinite(r['loss'])
            and 0 <= r['norm'] < math.inf
            and elapsed < r['seconds'] <= fit['train_seconds'],
            'Changed training trace',
        )
        elapsed = r['seconds']
    need(i == 384, 'Missing steps')
    return dict(tokens=tokens, targets=targets)


def analyze(by_fit, success):
    scores, pairs = {}, {}
    gate = True
    for i in '12':
        primary = {}
        for kind in KINDS:
            names = [f'{kind}-{fold}{i}' for fold in 'ab']
            result = {}
            for side in ('taught', 'omitted'):
                result[side] = {}
                for form in data.FORMS:
                    a, b = [by_fit[k][side][form] for k in names]
                    result[side][form] = {k: a[k] + b[k] for k in a}
            scores[kind + i] = result
            primary[kind] = success[names[0]] + success[names[1]]
        p = delta([0] * 48 + [1] * 48, primary['uniform'], primary['learned'])
        pairs[i] = p
        a, b = [scores[k + i]['taught']['changed'] for k in KINDS]
        gate = gate and b['pairs'] >= a['pairs'] + 5 and p['interval_pp'][0] > 0 and b['other'] < a['other']
    return dict(scores=scores, paired=pairs, promising=gate)


def report(run, plan, timings):
    info = read(run / 'results.json')
    fits = info['fits']
    need(
        set(fits) == set(ARMS) and timings['authors']['observed_training_steps'] == TOTAL,
        'Incomplete pair experiment',
    )
    rows = read(run / 'cohort.json')
    tok = load_tokenizer(parent())
    layouts = {fold: data.layout(tok, half(rows, fold))[0] for fold in 'ab'}
    metrics, success = {}, {}
    for name in ARMS:
        _, fold, _ = spec(name)
        fit = fits[name]
        folder = run / name
        m = dict(training=trace(folder, fit, layouts[fold], half(rows, fold)))
        records, t = outputs(folder / 'probe.jsonl', 1152, fit['probe'])
        m['evaluation_seconds'] = round(t, 4)
        offset = 0
        for f in 'ab':
            side = 'taught' if f == fold else 'omitted'
            m[side] = {}
            for form in data.FORMS:
                m[side][form], paired = data.score(records[offset : offset + 192], half(rows, f), form)
                if side == 'taught' and form == 'changed':
                    success[name] = paired
                offset += 192
        metrics[name] = m
    for i in '12':
        for fold in 'ab':
            a, b = [f'{kind}-{fold}{i}' for kind in KINDS]
            need(
                fits[a]['init'] == fits[b]['init'] and metrics[a]['training'] == metrics[b]['training'],
                'Unmatched pair fits',
            )
    return dict(
        device=info['device'],
        coverage=plan['coverage'],
        training=fits,
        metrics=metrics,
        setup=info['setup'],
        battery=cpu_reserve.audit(run, info, END),
        **analyze(metrics, success),
    )
