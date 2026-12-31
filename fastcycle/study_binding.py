"""One controlled study of competing prefixes using spent development facts."""

import json
import math
from collections import Counter
from datetime import datetime

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import legacy_scorer, normalized
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import acquisition_data as data
from . import binding_data as batches
from . import study_acquisition as previous
from . import study_cache as cache
from . import study_recall as prior
from .power_budget import action
from .study_acquisition import FACTS, combine, half, hits, questions, rate
from .study_blind import delta
from .study_compact import outputs
from .study_grounding_eval import breadth
from .study_joint import parent

END = datetime.fromisoformat('2026-12-31T05:30:00+01:00').timestamp()
REPORTS = ROOT / 'reports/binding-2026-12-30'
KINDS = ['mixed', 'typed', 'typed-extra', 'mixed-extra']
SEEDS = [30127001, 30127002]
ARMS = [
    f'{kind}-{fold}{i}'
    for i in '12'
    for fold in ('ab' if i == '1' else 'ba')
    for kind in (KINDS if i == '1' else reversed(KINDS))
]
TOTAL = data.STEPS * len(ARMS)
RECIPE = dict(
    previous.RECIPE,
    arms=ARMS,
    seeds=SEEDS,
    seconds=3600,
    phases=['binding'],
    cutoff=END,
    discrimination=0.5,
    cached_frames=batches.FRAMES,
)


def inputs(run):
    return previous.inputs(run) + [
        REPORTS / 'PROTOCOL.md',
        *(
            ROOT / 'fastcycle' / f'{name}.py'
            for name in (
                'study_acquisition',
                'binding_worker',
                'binding_launch',
                'binding_data',
                'power_budget',
                'supervised',
                'campaign',
            )
        ),
    ]


def worker(phase):
    return 'fastcycle.binding_worker'


def spec(name):
    need(name in ARMS, 'Unknown arm')
    return SEEDS[int(name[-1]) - 1], name[-2], name.startswith('typed'), '-extra-' in name


def prepare(run):
    need(sha(FACTS) == RECIPE['facts'], 'Changed cohort')
    facts = read(FACTS)
    tok = load_tokenizer(parent())
    distribution = {}
    for fold in 'ab':
        rows = half(facts, fold)
        packed = batches.training_frames(data.pack(tok, rows, False))
        table = batches.branches(rows, packed)
        for seed in SEEDS:
            plans = [list(batches.schedule(rows, seed, grouped)) for grouped in (False, True)]
            batches.validate(rows, packed, *plans)
            for f, idx in plans[1][:12]:
                batches.arguments(*(v[f, list(idx)] for v in packed), idx, table)
        distribution[fold] = dict(
            types=Counter(r['kind'] for r in rows),
            branch_positions=sum(w > 0 for row in table for _, _, w in row),
        )
    need(distribution['a']['types'] == distribution['b']['types'], 'Wrong halves')
    return dict(
        halves=distribution,
        probe=len(questions(facts)),
        development=len(prior.fact_dev()[0]),
        updates=TOTAL,
        draws=8 * data.STEPS,
    )


def trace(folder, item, packed, rows):
    seed, _, grouped, _ = spec(folder.name)
    path = folder / 'adapter.safetensors'
    log = folder / 'steps.jsonl'
    need(sha(path) == item['weights'] and sha(log) == item['steps'], 'Changed endpoint')
    cache.tensors(path)
    elapsed = item['build_seconds']
    need(
        0 < elapsed < item['train_seconds']
        and item['peak_mib'] > 0
        and item['cache_bytes'] == batches.FRAMES * data.SIZE * (data.WIDTH - 1) * 768 * 4,
        'Invalid cache',
    )
    tokens = targets = 0
    steps = []
    for i, (line, (f, idx)) in enumerate(
        zip(log.read_bytes().splitlines(), batches.schedule(rows, seed, grouped), strict=True), 1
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


def analyze(success, types, swaps):
    scores = {'start': {k: sum(v) for k, v in success['start'].items()}}
    paired = {}
    for i in '12':
        taught = {}
        for name in KINDS:
            a, b = [success[f'{name}-{fold}{i}'] for fold in 'ab']
            taught[name] = combine(a, b)
            omitted = combine(b, a)
            key = name + i
            scores[key] = {
                side: {k: sum(v) for k, v in table.items()}
                for side, table in [('taught', taught[name]), ('omitted', omitted)]
            }
            scores[key]['wrong_target'] = {
                side: sum(swaps[f'{name}-{fold}{i}'][side] for fold in 'ab') for side in ('taught', 'omitted')
            }
            scores[key]['by_type'] = {
                k: sum(h for t, h in zip(types, taught[name]['joint'], strict=True) if t == k)
                for k in data.RULES
            }
            paired[key + '_vs_omitted'] = delta(types, omitted['joint'], taught[name]['joint'])
        for before, after in [(0, 3), (1, 2), (0, 1), (3, 2)]:
            x, y = KINDS[before], KINDS[after]
            paired[y + i + '_vs_' + x + i] = delta(types, taught[x]['joint'], taught[y]['joint'])
    return scores, paired


def promising(scores):
    for i in '12':
        a, b = [scores[k + i] for k in ('mixed', 'mixed-extra')]
        if not (
            b['taught']['joint'] >= a['taught']['joint'] + 5
            and b['wrong_target']['taught'] < a['wrong_target']['taught']
            and b['taught']['original'] >= a['taught']['original']
            and b['omitted']['joint'] >= a['omitted']['joint']
        ):
            return False
    return True


def power(run, results):
    rows = [json.loads(line) for line in (run / 'battery.jsonl').read_bytes().splitlines()]
    auth = read(run / 'authorization.json')
    end = read(run / 'status.json')['heartbeat']
    need(
        sha(run / 'battery.jsonl') == results['power_digest']
        and rows
        and action(rows[0], starting=True) == 'run',
        'Bad admission',
    )
    rest = False
    last = auth['start']
    for row in rows:
        need(
            last <= row['at'] <= end <= auth['deadline'] <= END and -5 <= row['at'] - row['ts'] <= 46,
            'Timing drift',
        )
        need(action(row, resting=rest) == row['state'] != 'stop', 'Power guard drift')
        rest = row['state'] == 'rest'
        last = row['at']
    return dict(
        start=rows[0]['percent'],
        minimum=min(r['percent'] for r in rows),
        end=rows[-1]['percent'],
        states=Counter(r['state'] for r in rows),
        paced_seconds=sum(r['delay'] for r in rows),
        max_gap=round(max(b['at'] - a['at'] for a, b in zip(rows, rows[1:])), 3),
        digest=results['power_digest'],
    )


def report(run, plan, timings):
    inventory = read(run / 'results.json')
    results = inventory['fits']
    need(
        set(results) == {'start', *ARMS} and timings['binding']['observed_training_steps'] == TOTAL,
        'Incomplete study',
    )
    rows = read(FACTS)
    tok = load_tokenizer(parent())
    scorer = legacy_scorer()
    dev = prior.fact_dev()[1]
    expected = [r['answer'] for r in rows]
    metrics, success, logs, swaps = {}, {}, {}, {}
    for k, item in results.items():
        folder = run / k
        records, t = outputs(folder / 'probe.jsonl', 768, item['probe'])
        success[k] = hits(records, expected)
        answers, dt = outputs(folder / 'development.jsonl', 30, item['dev'])
        need(all(r['method'] == 'causal' for r in answers), 'Changed route')
        metrics[k] = dict(
            development_facts=breadth(dev, answers, scorer)[0]['correct'],
            development_seconds=round(dt, 4),
            development_cutoffs=sum(r['stop_reason'] == 'token_limit' for r in answers),
            probe_seconds=round(t, 4),
            cutoffs=sum(r['stop_reason'] == 'token_limit' for r in records),
        )
        if k == 'start':
            continue
        _, fold, _, _ = spec(k)
        sample = half(rows, fold)
        trained = {normalized(r['answer']) for r in sample}
        swaps[k] = dict(taught=0, omitted=0)
        for j, r in enumerate(records[576:]):
            if (
                r['stop_reason'] == 'complete'
                and not success[k]['joint'][j]
                and normalized(r['generated']) in trained
            ):
                swaps[k]['taught' if (j < 96) == (fold == 'a') else 'omitted'] += 1
        packed = batches.training_frames(data.pack(tok, sample, False))
        logs[k], metrics[k]['training'] = trace(folder, item, packed, sample)
    for i in '12':
        for fold in 'ab':
            names = [f'{kind}-{fold}{i}' for kind in KINDS]
            a, b, c, d = [logs[k] for k in names]
            need(
                a == d
                and b == c
                and all(metrics[k]['training'] == metrics[names[0]]['training'] for k in names),
                'Unmatched batches',
            )
            sample = half(rows, fold)
            batches.validate(sample, batches.training_frames(data.pack(tok, sample, False)), a, b)
    scores, paired = analyze(success, [r['kind'] for r in rows], swaps)
    return dict(
        coverage=plan['coverage'],
        training=results,
        metrics=metrics,
        scores=scores,
        paired=paired,
        promising=promising(scores),
        battery=power(run, inventory),
    )
