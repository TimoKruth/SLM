"""Six new paired seeds for selector stability and a shared-cache integrity check."""

import json
import math
from statistics import median

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import check_weights, read

from . import cpu_reserve
from . import study_authors as prior
from .study_authors import END, batches, data, half, parent
from .study_authors import rate as rate
from .study_blind import delta

RUN = ROOT / 'runs/scale-2026-12-31'
REPORTS = ROOT / 'reports/scale-2026-12-31'
KINDS = ['ordinary', 'scaled']
SEEDS = list(range(311231, 311237))
ARMS = [
    f'{kind}-{fold}{i}'
    for i in range(1, 7)
    for fold in ('ab' if i % 2 else 'ba')
    for kind in (KINDS if i % 2 else reversed(KINDS))
]
TOTAL = 384 * len(ARMS)
COHORT = prior.RUN / 'cohort.json'
RECIPE = dict(
    arms=ARMS,
    phases=['scale'],
    seconds=5400,
    device='cpu',
    cutoff=END,
    updates=384,
    seeds=SEEDS,
    base=prior.RECIPE['base'],
    peak=0.003,
)


def worker(phase):
    return 'fastcycle.scale_worker'


def inputs(run):
    return prior.inputs(prior.RUN) + [
        prior.RUN / 'plan.json',
        prior.REPORTS / 'aggregate.json',
        REPORTS / 'PROTOCOL.md',
        *(
            ROOT / 'fastcycle' / f'{k}.py'
            for k in ('study_authors', 'scale_worker', 'shared_prefix', 'scale_launch', 'scale_head')
        ),
    ]


def spec(name):
    need(name in ARMS, 'Unknown selector')
    return SEEDS[int(name[-1]) - 1], name[-2], name.startswith('scaled-')


def prepare(run):
    plan = read(prior.RUN / 'plan.json')
    need(
        run == RUN
        and sha(prior.RUN / 'plan.json') == read(prior.REPORTS / 'aggregate.json')['plan_sha256']
        and plan['inputs'][str(COHORT)] == sha(COHORT),
        'Prior cohort drift',
    )
    rows = read(COHORT)
    tok = load_tokenizer(parent())
    halves = {f: data.validate(tok, half(rows, f)) for f in 'ab'}
    need(halves == plan['coverage']['halves'], 'Changed packing')
    return dict(halves=halves, records=len(rows), updates=TOTAL, probes=1152, checked=12 * 8 * len(ARMS))


def trace(folder, fit, layout, rows):
    seed, _, _ = spec(folder.name)
    path = folder / 'adapter.safetensors'
    log = folder / 'steps.jsonl'
    need(sha(path) == fit['weights'] and sha(log) == fit['steps'], 'Changed fit')
    check_weights(path)
    with path.open('rb') as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
    need(
        {k: v['shape'] for k, v in header.items() if k != '__metadata__'}
        == dict(left=[768, 464], right=[464, 768], gate=[768, 2]),
        'Wrong gate dimensions',
    )
    tokens = targets = 0
    elapsed = 0
    for i, (line, (frame, idx)) in enumerate(
        zip(log.read_bytes().splitlines(), batches.schedule(rows, seed, False), strict=True), 1
    ):
        slots = np.array(idx) + frame * 96
        tokens += int(layout[1][slots].sum() + np.count_nonzero(layout[-1][slots]))
        targets += int(np.count_nonzero(layout[-1][slots]))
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


def replay(run, tok, info):
    path = run / 'answers.jsonl'
    need(sha(path) == info['responses'], 'Changed responses')
    records = {k: [] for k in ARMS}
    times = []
    seconds = 0.0
    stops = {tok.token_to_id(t) for t in ('<eos>', '<bos>', '<pad>', '<question>')}
    for j, line in enumerate(path.read_bytes().splitlines()):
        row = json.loads(line)
        need(row['offset'] == 8 * j and set(row['ids']) == set(ARMS) and row['shared'] > 0, 'Missing output')
        seconds += row['shared']
        if j % 12 == 0:
            need(
                row['reference'] == row['ids'] and row['direct'] > 0 and row['direct_first'] == (j % 24 == 0),
                'Cache drift',
            )
            times.append(dict(shared=row['shared'], direct=row['direct'], direct_first=row['direct_first']))
            seconds += row['direct']
        else:
            need('reference' not in row and 'direct' not in row, 'Extra pass')
        for k, outputs in row['ids'].items():
            need(len(outputs) == 8, 'Missing batch')
            for seq in outputs:
                need(
                    len(seq) <= 16 and all(type(i) is int and 0 <= i < 16384 and i not in stops for i in seq),
                    'Bad token',
                )
                records[k].append(
                    dict(
                        method='causal',
                        generated=tok.decode(seq),
                        generated_tokens=len(seq),
                        stop_reason='token_limit' if len(seq) == 16 else 'complete',
                    )
                )
    need(j == 143 and len(times) == 12, 'Bad probe coverage')
    return records, dict(comparisons=times, seconds=seconds, checked=len(times) * 8 * len(ARMS))


def analyze(fits, metrics, primary):
    totals, paired, passes = {}, {}, {}
    for i in '123456':
        flags = []
        for kind in KINDS:
            names = [f'{kind}-{fold}{i}' for fold in 'ab']
            flags.append(all(fits[n]['gates'][j][j] >= 0.90 for n in names for j in (0, 1)))
            counts = {}
            for side in ('taught', 'omitted'):
                counts[side] = {}
                for form in data.FORMS:
                    a, b = [metrics[n][side][form] for n in names]
                    counts[side][form] = {k: a[k] + b[k] for k in a}
            totals[kind + i] = counts
        passes[i] = flags
        a, b = [primary[f'{k}-a{i}'] + primary[f'{k}-b{i}'] for k in KINDS]
        paired[i] = delta([0] * 48 + [1] * 48, a, b)
    wins = sum(not a and b for a, b in passes.values())
    losses = sum(a and not b for a, b in passes.values())
    n = wins + losses
    probability = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(wins, losses) + 1)) / 2**n)
    changes = [p['candidate'] - p['baseline'] for p in paired.values()]
    others = [sum(totals[k + i]['taught']['changed']['other'] for i in '123456') for k in KINDS]
    gate = (
        sum(b for a, b in passes.values()) >= 5
        and wins > losses
        and median(changes) > 0
        and others[1] < others[0]
    )
    return dict(
        scores=totals,
        paired=paired,
        routing=passes,
        wins=wins,
        losses=losses,
        sign_probability=probability,
        median_change=median(changes),
        promising=gate,
    )


def report(run, plan, timings):
    info = read(run / 'results.json')
    fits = info['fits']
    need(set(fits) == set(ARMS) and timings['scale']['observed_training_steps'] == TOTAL, 'Incomplete study')
    rows = read(COHORT)
    tok = load_tokenizer(parent())
    layouts = {fold: data.layout(tok, half(rows, fold))[0] for fold in 'ab'}
    records, cache = replay(run, tok, info)
    metrics, primary = {}, {}
    for name in ARMS:
        _, fold, _ = spec(name)
        m = dict(training=trace(run / name, fits[name], layouts[fold], half(rows, fold)))
        offset = 0
        for f in 'ab':
            side = 'taught' if f == fold else 'omitted'
            m[side] = {}
            for form in data.FORMS:
                m[side][form], paired = data.score(records[name][offset : offset + 192], half(rows, f), form)
                if side == 'taught' and form == 'changed':
                    primary[name] = paired
                offset += 192
        metrics[name] = m
    for i in '123456':
        for fold in 'ab':
            a, b = [f'{kind}-{fold}{i}' for kind in KINDS]
            need(
                fits[a]['init'] == fits[b]['init'] and metrics[a]['training'] == metrics[b]['training'],
                'Unmatched fit',
            )
    return dict(
        device=info['device'],
        coverage=plan['coverage'],
        training=fits,
        metrics=metrics,
        setup=info['setup'],
        battery=cpu_reserve.audit(run, info, END),
        cache=cache,
        **analyze(fits, metrics, primary),
    )
