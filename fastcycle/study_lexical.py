"""One fixed CPU choice screen with a separate held-out scoring step."""

import json
import math
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import legacy_scorer, normalized
from screening.policy import score
from screening.prepare import DATA, DEV, need
from tools.screen_report import read

from . import gap, learning_data, lexical, long_data, retired_panels
from .evening_panel import GAP
from .gap_panel import BLIND
from .long_panel import grams
from .options import parse_options
from .replication_panel import PREVIOUS, SUITE, body_key
from .study_blind import delta
from .study_exam import BASE, development
from .study_merge import partition

REPORTS = ROOT / 'reports/lexical-2026-12-31'
RUN = ROOT / 'runs/lexical-2026-12-31'
MERGE = ROOT / 'reports/learning-2026-12-30/merge.json'
SCORES = ROOT / 'runs/merge-2026-12-30/shared/scores.npy'
END = datetime.fromisoformat('2026-12-31T18:30:00+01:00').timestamp()
ARMS = ['control', 'lexical', 'half', 'full']
RECIPE = dict(
    phases=['lexical'],
    seconds=1200,
    cutoff=END,
    seed=311201,
    epochs=4,
    batch=64,
    rate=0.12,
    initial=0.1,
    width=lexical.WIDTH,
    arms=ARMS,
    scores='6d3b728884ba332467f81b25f478bfa1efa570a3bcb62584a6a60b7336240050',
)


def worker(phase):
    return 'fastcycle.lexical_worker'


def inputs(run):
    files = read(run / 'code.json')
    need(all(f.endswith('.py') and '/' not in f and '..' not in f for f in files), 'Unsafe source inventory')
    return [
        *(ROOT / 'fastcycle' / name for name in files),
        ROOT / 'tools/diagnose_reference_pilot.py',
        REPORTS / 'PROTOCOL.md',
        MERGE,
        SCORES,
        DEV,
        BASE,
        gap.EVAL / 'breadth.jsonl',
        gap.EVIDENCE,
        DATA / 'records.jsonl',
        DATA / 'confirmation.jsonl',
        PREVIOUS,
        SUITE,
        BLIND,
        GAP,
        retired_panels.REQUESTS,
        learning_data.EXCLUDE,
        run / 'train.jsonl',
        run / 'requests.json',
        run / 'code.json',
    ]


def key(item):
    return normalized(item.stem), tuple(sorted(map(normalized, item.texts)))


def training(rows, retired, blocked, counts):
    groups, prompts, bodies = retired
    refs = defaultdict(set)
    pool = []
    for source, p, a, group in rows:
        if source not in long_data.ROUTES['option']:
            continue
        if (
            group in groups
            or normalized(p) in prompts
            or body_key(p) in bodies
            or not blocked.isdisjoint(grams(p))
        ):
            counts['retired'] += 1
            continue
        item = parse_options(p)
        if not item or (target := item.target(a)) is None or learning_data.quality(item):
            counts['unusable'] += 1
            continue
        k = key(item)
        refs[k].add(normalized(item.texts[target]))
        pool.append((k, source, p, target, group))
    seen = set()
    for k, source, p, target, group in pool:
        if len(refs[k]) != 1:
            counts['ambiguous'] += 1
        elif k in seen:
            counts['duplicates'] += 1
        else:
            seen.add(k)
            yield dict(source=source, prompt=p, target=target, group=group)


def prepare(run):
    gap.baseline()
    need(sha(SCORES) == read(MERGE)['models']['shared']['scores'] == RECIPE['scores'], 'Stale shared logits')
    ids, rest, prompts, _ = partition()
    need(len(ids) == 723 and len(rest) == 298, 'Choice route drift')
    held = {key(parse_options(q)) for q in prompts}
    excluded = Counter()
    retired = retired_panels.exclusions()
    blocked = learning_data.exclusions()
    totals = Counter()
    with (run / 'train.jsonl').open('x') as out:
        for record in training(long_data.reservoir(), retired, blocked, excluded):
            if key(parse_options(record['prompt'])) in held:
                excluded['dev_option_permutation'] += 1
                continue
            totals[record['source']] += 1
            out.write(json.dumps(record, ensure_ascii=False) + '\n')
    need(sum(totals.values()) > 10000 and len(totals) >= 15, 'Insufficient train coverage')
    write(run / 'requests.json', prompts)
    write(run / 'code.json', sorted(p.name for p in (ROOT / 'fastcycle').glob('*.py')))
    return dict(training=sum(totals.values()), by_source=totals, rejected=excluded, development=len(ids))


def marks(task, item, scorer):
    grades = [
        score(task, 'original', dict(text=a, tokens=1, stop='complete'), scorer)['correct']
        for a in item.answers
    ]
    need(sum(grades) == 1, 'Ambiguous support')
    return grades.index(1)


def summarize(sources, targets, choices):
    hits = {name: [int(c[name] == y) for c, y in zip(choices, targets, strict=True)] for name in ARMS}
    by_source = defaultdict(Counter)
    for i, src in enumerate(sources):
        by_source[src].update({'tasks': 1, **{name: h[i] for name, h in hits.items()}})
    return dict(
        tasks=len(sources),
        by_source=by_source,
        correct={k: sum(h) for k, h in hits.items()},
        changed={name: sum(c[name] != c['control'] for c in choices) for name in ARMS[1:]},
        paired={k: delta(sources, hits['control'], hits[k]) for k in ARMS[1:]},
    )


def report(run, plan, timings):
    info = read(run / 'results.json')
    n = plan['coverage']['training']
    steps = math.ceil(n / RECIPE['batch']) * RECIPE['epochs']
    need(
        info['steps'] == timings['lexical']['observed_training_steps'] == steps
        and read(run / 'status.json')['deadline'] <= END
        and info['rows'] == n,
        'Budget or step drift',
    )
    for name in ('weights.npy', 'decisions.json', 'battery.jsonl'):
        need(sha(run / name) == info['hashes'][name], 'Changed artifact')
    from .lexical_worker import safe

    readings = [json.loads(line) for line in (run / 'battery.jsonl').read_bytes().splitlines()]
    auth = read(run / 'authorization.json')
    last = auth['start']
    for i, r in enumerate(readings):
        need(
            safe(r, i == 0) and last <= r['at'] <= auth['deadline'] and -5 <= r['at'] - r['ts'] <= 46,
            'Unsafe battery history',
        )
        last = r['at']
    levels = [r['percent'] for r in readings]
    need(
        len(levels) >= 2
        and info['battery']
        == dict(first=levels[0], minimum=min(levels), last=levels[-1], samples=len(levels)),
        'Battery summary drift',
    )
    weights = np.load(run / 'weights.npy', allow_pickle=False)
    need(weights.shape == (lexical.WIDTH,) and np.isfinite(weights).all(), 'Bad model')
    ids, _, questions, _ = partition()
    need(
        questions == read(run / 'requests.json') and sha(SCORES) == RECIPE['scores'],
        'Changed prompts or model',
    )
    saved = read(run / 'decisions.json')
    dev = development()
    scorer = legacy_scorer()
    rows = []
    for i, q, dual, r in zip(ids, questions, np.load(SCORES, allow_pickle=False), saved, strict=True):
        task = dev[i][0]
        item = parse_options(q)
        count = len(item.texts)
        need(task['prompt'] == q and r['index'] == len(rows), 'Prompt order drift')
        need(lexical.decisions(dual[:2, :count], r['logits']) == r['choices'], 'Decision mismatch')
        rows.append((task['source'], marks(task, item, scorer), r['choices'], count))

    def subset(selected):
        src, gold, guess, _ = zip(*selected, strict=True)
        return summarize(src, gold, guess)

    all_rows = subset(rows)
    many = subset([r for r in rows if r[3] >= 4])
    need(all_rows['correct']['control'] == 363 and len(rows) == 723 and many['tasks'] == 277, 'Control drift')
    reference = read(MERGE)['metrics']['shared-dual']['by_source']
    for src, values in all_rows['by_source'].items():
        need(reference[src] == dict(correct=values['control'], tasks=values['tasks']), 'Source mismatch')
    return dict(
        coverage=plan['coverage'],
        fit=info,
        all=all_rows,
        many=many,
        advance=all_rows['correct']['half'] >= 371 and many['correct']['half'] >= many['correct']['control'],
    )
