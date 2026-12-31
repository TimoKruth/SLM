"""Lock CPU training and inference, draw fresh internal groups and grade once all policies finish."""

import json
import math
import secrets
from collections import Counter
from types import SimpleNamespace

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import legacy_scorer
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import cpu_reserve, evening_panel, gap, retired_panels, specialist
from . import study_capped as training
from . import study_lexical as first
from .options import encode_options, parse_options
from .replication_panel import task
from .run import inputs as freeze
from .study_blind import delta
from .study_day import END
from .study_joint import parent

RUN = ROOT / 'runs/specialists-2026-12-31'
REPORTS = ROOT / 'reports/specialists-2026-12-31'
TRAIN = training.RUN / 'train.jsonl'
RECIPE = dict(
    phases=['specialists'],
    seconds=1800,
    cutoff=END,
    device='cpu',
    quota=200,
    seeds=[311202, 311203],
    batch=64,
    rate=0.08,
    initial=0.1,
    epochs=2,
    scale=specialist.SCALE,
    cap=specialist.CAP,
    base=gap.BASE,
    train='8232a3391a4d1ac0ded2cbf01f7245ee05153501feff5ef245359d856902c416',
)
ARMS = ('control', 'specialist', 'combined')


def worker(phase):
    return 'fastcycle.specialist_worker'


def fixed(run):
    return first.inputs(training.RUN) + [
        REPORTS / 'PROTOCOL.md',
        ROOT / 'reports/binding-cpu-2026-12-31/PROTOCOL.md',
        gap.WEIGHTS,
        *parent().inputs,
        training.RUN / 'plan.json',
        *(
            ROOT / 'fastcycle' / f'{k}.py'
            for k in ('cpu_reserve', 'study_day', 'specialist', 'specialist_worker', 'specialist_launch')
        ),
    ]


def inputs(run):
    return fixed(run) + [run / 'freeze.json', run / 'requests.json']


def included():
    with TRAIN.open() as stream:
        for line in stream:
            row = json.loads(line)
            p = parse_options(row['prompt'])
            n = len(p.texts)
            if n in specialist.SIZES:
                yield n, p, row


def collect(seed):
    blocked = set()
    sizes = Counter()
    sources = set()
    for n, item, row in included():
        blocked.add(first.key(item))
        sizes[str(n)] += 1
        sources.add(row['source'])
    need(len(blocked) == sum(sizes.values()) and len(sizes) == 2, 'Training inventory drift')
    retired = retired_panels.exclusions()
    pool, groups, prompts, bodies = evening_panel.screen()
    for held, later in zip((groups, prompts, bodies), retired, strict=True):
        held.update(later)
    pool = {src: rows for src, rows in pool.items() if src in sources}
    tok = load_tokenizer(parent())
    scorer = legacy_scorer()

    def accept(row):
        if row['original_split'] != 'train':
            return False
        p = parse_options(row['prompt'])
        if not p or len(p.texts) not in specialist.SIZES or first.key(p) in blocked:
            return False
        x = encode_options(tok, p)
        if not x or len(x) > 512:
            return False
        try:
            # Only validate support. Predictions do not exist at draw time.
            first.marks(task(row), p, scorer)
        except (ValueError, IndexError):
            return False
        blocked.add(first.key(p))
        return True

    rows, info = evening_panel.draw(pool, groups, prompts, bodies, seed, accept, RECIPE['quota'])
    need(len(rows) == len({r['group'] for r in rows}) >= 800 and info['sources'] >= 10, 'Panel too small')
    info['by_size'] = dict(Counter(str(len(parse_options(r['prompt']).texts)) for r in rows))
    return rows, dict(draw=info, training=sizes)


def prepare(run):
    need(run == RUN and sha(TRAIN) == RECIPE['train'] and sha(gap.WEIGHTS) == RECIPE['base'], 'Wrong inputs')
    policy = SimpleNamespace(__file__=__file__, inputs=fixed)
    lock = freeze(policy, run)
    write(run / 'freeze.json', lock)
    seed = secrets.token_hex(32)
    rows, info = collect(seed)
    write(run / 'sealed.json', dict(seed=seed, records=rows))
    write(run / 'requests.json', [r['prompt'] for r in rows])
    need(lock == freeze(policy, run), 'Policies changed during draw')
    return dict(**info, key=sha(run / 'sealed.json'))


def summarize(rows):
    by_source = {}
    hits = {k: [] for k in ARMS}
    sources = []
    for src, _, y, choices in rows:
        sources.append(src)
        counts = by_source.setdefault(src, Counter())
        counts['tasks'] += 1
        for arm in ARMS:
            hit = int(choices[arm] == y)
            counts[arm] += hit
            hits[arm].append(hit)
    pairs = {k: delta(sources, hits['control'], hits[k]) for k in ARMS[1:]}
    macro = (
        100 * sum((v['combined'] - v['control']) / v['tasks'] for v in by_source.values()) / len(by_source)
    )
    return dict(
        tasks=len(rows),
        correct={k: sum(v) for k, v in hits.items()},
        by_source=by_source,
        paired=pairs,
        macro_pp=round(macro, 5),
        changed={k: sum(c['control'] != c[k] for _, _, _, c in rows) for k in ARMS[1:]},
    )


def report(run, plan, timings):
    info = read(run / 'results.json')
    cov = plan['coverage']
    need(
        read(run / 'freeze.json')
        == {
            k: v
            for k, v in plan['inputs'].items()
            if k not in {str(run / 'freeze.json'), str(run / 'requests.json')}
        },
        'Policy drift',
    )
    need(sha(gap.WEIGHTS) == RECIPE['base'] and sha(TRAIN) == RECIPE['train'], 'Training input mismatch')
    steps = 0
    for size, n in cov['training'].items():
        fit = info['fits'][size]
        need(
            fit['weights'] == sha(run / f'head-{size}.npy')
            and fit['rows'] == n
            and fit['steps'] == math.ceil(n / RECIPE['batch']) * RECIPE['epochs'],
            'Incomplete head',
        )
        specialist.load(run / f'head-{size}.npy')
        steps += fit['steps']
    need(steps == timings['specialists']['observed_training_steps'], 'Monitor mismatch')
    battery = cpu_reserve.audit(run, info, END)
    prompts = read(run / 'requests.json')
    need(
        sha(run / 'decisions.json') == info['predictions']
        and sha(run / 'dual.npy') == info['dual']
        and info['evaluations'] == 2 * len(prompts),
        'Incomplete predictions',
    )
    choices = []
    for q, s, r in zip(
        prompts, np.load(run / 'dual.npy', allow_pickle=False), read(run / 'decisions.json'), strict=True
    ):
        n = len(parse_options(q).texts)
        need(
            r['index'] == len(choices)
            and specialist.decide(s[:, :n], r['logits']) == r['choices']
            and np.isnan(s[:, n:]).all(),
            'Choice drift',
        )
        choices.append(r['choices'])
    need(
        len(choices) == cov['draw']['items'] and sha(run / 'sealed.json') == cov['key'],
        'Missing sealed items',
    )
    key = read(run / 'sealed.json')
    rows, coverage = collect(key['seed'])
    need(
        rows == key['records']
        and dict(**coverage, key=cov['key']) == cov
        and [r['prompt'] for r in rows] == prompts,
        'Draw drift',
    )
    scorer = legacy_scorer()
    scored = []
    for row, c in zip(rows, choices, strict=True):
        p = parse_options(row['prompt'])
        scored.append((row['source'], len(p.texts), first.marks(task(row), p, scorer), c))
    overall = summarize(scored)
    split = {str(k): summarize([r for r in scored if r[1] == k]) for k in specialist.SIZES}
    promising = (
        overall['paired']['combined']['interval_pp'][0] > 0
        and overall['macro_pp'] > 0
        and all(s['correct']['combined'] >= s['correct']['control'] for s in split.values())
    )
    return dict(
        coverage=coverage,
        battery=battery,
        execution=info,
        overall=overall,
        by_size=split,
        promising=promising,
    )
