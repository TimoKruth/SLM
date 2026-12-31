"""Paired token interaction fits with exact cached dual-order controls."""

import json
import math
from collections import Counter, defaultdict

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import legacy_scorer, normalized
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import check_weights, read

from . import cpu_reserve, retired_external, retired_panels
from . import interaction_head as head
from . import study_context as prior
from .long_panel import grams
from .options import parse_options
from .replication_panel import body_key
from .study_blind import delta
from .study_day import END

RUN = ROOT / 'runs/interaction-2026-12-31'
REPORTS = ROOT / 'reports/interaction-2026-12-31'
TRAIN = prior.RUN / 'train.jsonl'
DEV = prior.REQUESTS
FILES = {
    'train-logits.npy': '859bc9fe15e99b2d81e0ac87317565c8444092cb4f25373ee844c34f7efe1976',
    'eval-logits.npy': '0065cb61d2ef33716a555b5090b7cfbfab3d7a1449a42c0594e0b4b51d44d5b2',
}
ARMS = ['uniform1', 'attention1', 'attention2', 'uniform2']
RECIPE = dict(
    arms=ARMS,
    phases=['interaction'],
    seconds=5400,
    cutoff=END,
    device='cpu',
    base=prior.RECIPE['base'],
    seeds=[311241, 311242],
    epochs=3,
    batch=64,
    updates=1125,
    rate=0.001,
)
TOTAL = 4500


def worker(phase):
    return 'fastcycle.interaction_worker'


def inputs(run):
    return prior.inputs(prior.RUN) + [
        prior.RUN / 'plan.json',
        prior.RUN / 'results.json',
        prior.REPORTS / 'aggregate.json',
        *(prior.RUN / k for k in FILES),
        retired_external.REQUESTS,
        REPORTS / 'PROTOCOL.md',
        *(
            ROOT / 'fastcycle' / f'{k}.py'
            for k in (
                'study_context',
                'interaction_head',
                'interaction_launch',
                'interaction_worker',
                'retired_external',
            )
        ),
    ]


def logits(which):
    return np.load(prior.RUN / (which + '-logits.npy'), allow_pickle=False)


def prepare(run):
    plan = read(prior.RUN / 'plan.json')
    need(
        run == RUN
        and sha(prior.RUN / 'plan.json') == read(prior.REPORTS / 'aggregate.json')['plan_sha256']
        and all(plan['inputs'][str(p)] == sha(p) for p in (TRAIN, DEV, prior.first.gap.WEIGHTS)),
        'Parent inputs changed',
    )
    hashes = read(prior.RUN / 'results.json')['hashes']
    need(all(sha(prior.RUN / k) == hashes[k] == v for k, v in FILES.items()), 'Logit drift')
    training = prior.examples(TRAIN)
    qs = read(DEV)
    need(prior.first.partition()[2] == qs and len(qs) == 723 and len(training) == 23943, 'Partition drift')
    groups, prompts, bodies = retired_panels.exclusions()
    blocked = retired_external.exclusions()
    for r in training:
        p = r['prompt']
        need(
            r['group'] not in groups
            and normalized(p) not in prompts
            and body_key(p) not in bodies
            and blocked.isdisjoint(grams(p)),
            'Retired example',
        )
    tok = load_tokenizer(prior.parent())
    coverage = {}
    for name, questions in [('train', [r['prompt'] for r in training]), ('eval', qs)]:
        _, o, stats = head.pack(tok, questions)
        base = logits(name)
        valid = o[:, :, 0] != 0
        need(
            np.array_equal(np.isfinite(base), valid) and np.isneginf(base[~valid]).all(),
            'Invalid choice mask',
        )
        if name == 'train':
            need(
                all(0 <= r['target'] < valid[i].sum() for i, r in enumerate(training)),
                'Missing training target',
            )
        coverage[name] = stats
    return dict(**coverage, updates=TOTAL, by_source=Counter(r['source'] for r in training))


def batches(seed, size):
    rng = np.random.default_rng(seed)
    for _ in range(RECIPE['epochs']):
        ids = rng.permutation(size)
        for i in range(0, size, RECIPE['batch']):
            yield ids[i : i + RECIPE['batch']]


def seed_for(name):
    need(name in ARMS, 'Unknown arm')
    return RECIPE['seeds'][int(name[-1]) - 1]


def summarize(rows):
    sources, targets, choices, _ = zip(*rows, strict=True)
    hits = {k: [int(c[k] == y) for c, y in zip(choices, targets, strict=True)] for k in choices[0]}
    table = defaultdict(Counter)
    for i, src in enumerate(sources):
        table[src].update(dict(tasks=1, **{k: h[i] for k, h in hits.items()}))
    return dict(
        tasks=len(rows),
        by_source=table,
        correct={k: sum(h) for k, h in hits.items()},
        changed={k: sum(c[k] != c['control'] for c in choices) for k in hits if k != 'control'},
        paired={k: delta(sources, hits['control'], h) for k, h in hits.items() if k != 'control'},
        alignment=delta(sources, hits['uniform'], hits['attention']),
    )


def advance(all_rows, small, many):
    a = all_rows['correct']
    return (
        a['attention'] >= a['control'] + 8
        and a['attention'] > a['uniform']
        and min(a['attention1'], a['attention2']) > a['control']
        and all(r['correct']['attention'] >= r['correct']['control'] for r in (small, many))
    )


def trace(folder, fit, coverage):
    name = folder.name
    path = folder / 'head.safetensors'
    log = folder / 'steps.jsonl'
    need(sha(path) == fit['weights'] and sha(log) == fit['steps'], 'Training record drift')
    check_weights(path)
    with path.open('rb') as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
    shapes = {
        'map.weight': [32, 64],
        'map.bias': [32],
        'compare.weight': [64, 128],
        'compare.bias': [64],
        'aggregate.weight': [32, 128],
        'aggregate.bias': [32],
        'output': [32, 1],
    }
    need(
        {k: v['shape'] for k, v in header.items() if k != '__metadata__'} == shapes, 'Bad readout dimensions'
    )
    last = 0
    loss = 0.0
    losses = []
    n = coverage['train']['rows']
    for i, (line, idx) in enumerate(
        zip(log.read_bytes().splitlines(), batches(seed_for(name), n), strict=True), 1
    ):
        row = json.loads(line)
        need(
            row['step'] == i
            and row['indices'] == idx.tolist()
            and last < row['seconds'] <= fit['seconds']
            and 0 <= row['loss'] < math.inf
            and 0 <= row['norm'] < math.inf,
            'Training order drift',
        )
        last = row['seconds']
        loss += len(idx) * row['loss']
        if i % math.ceil(n / 64) == 0:
            losses.append(loss / n)
            loss = 0.0
    need(
        i == 1125
        and losses == fit['loss']
        and row['tokens'] == 3 * coverage['train']['tokens']
        and row['targets'] == 3 * n,
        'Wrong exposure',
    )
    path = folder / 'corrections.npy'
    need(sha(path) == fit['scores'], 'Changed predictions')
    forward, reverse = np.load(path, allow_pickle=False)
    error = float(np.max(np.abs(forward - reverse)))
    need(error == fit['max_error'] and error <= 1e-5, 'Order drift')
    return forward


def report(run, plan, timings):
    info = read(run / 'results.json')
    fits = info['fits']
    cov = plan['coverage']
    need(
        set(fits) == set(ARMS) and timings['interaction']['observed_training_steps'] == TOTAL, 'Fit inventory'
    )
    corrections = {k: trace(run / k, fits[k], cov) for k in ARMS}
    for i in '12':
        need(fits['uniform' + i]['init'] == fits['attention' + i]['init'], 'Unmatched initialization')
    decisions = head.decisions(logits('eval'), corrections)
    need(
        sha(run / 'choices.json') == info['choices'] and read(run / 'choices.json') == decisions,
        'Decision drift',
    )
    ids, _, questions, _ = prior.first.partition()
    need(questions == read(DEV), 'Changed questions')
    dev = prior.first.development()
    scorer = legacy_scorer()
    rows = []
    for i, (idx, q) in enumerate(zip(ids, questions, strict=True)):
        task = dev[idx][0]
        item = parse_options(q)
        need(task['prompt'] == q, 'Wrong task')
        rows.append(
            (
                task['source'],
                prior.first.marks(task, item, scorer),
                {k: v[i] for k, v in decisions.items()},
                len(item.texts),
            )
        )
    groups = [
        summarize(group) for group in (rows, [r for r in rows if r[3] < 4], [r for r in rows if r[3] >= 4])
    ]
    need(
        [g['tasks'] for g in groups] == [723, 446, 277] and groups[0]['correct']['control'] == 363,
        'Development drift',
    )
    return dict(
        coverage=cov,
        device=info['device'],
        battery=cpu_reserve.audit(run, info, END),
        setup=info['setup'],
        fits=fits,
        all=groups[0],
        small=groups[1],
        many=groups[2],
        advance=advance(*groups),
    )
