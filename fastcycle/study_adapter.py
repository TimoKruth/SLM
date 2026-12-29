"""Audit the SLM adapter and assistance on identical, reference-free requests."""

import json
import math
from collections import Counter, defaultdict
from statistics import median

from benchmark_eval.pilot import DEV_SHA256, select
from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import grade, legacy_scorer, load_tasks, prompt_for
from prompt_study.study import PILOT as REFERENCE
from prompt_study.study import PROFILES, journal, replay
from screening.prepare import CHECKPOINT, CHECKPOINT_SHA256, DEV, MODEL, need
from slm.artifacts import load_tokenizer, resolve_model, validate_weights
from slm.breadth import EVALUATION_SOURCE_FAMILY
from tools.screen_report import pairs, read

from .adapter import displayed, final, split_request, support
from .evidence import SOURCES, Evidence, files, records

READY = ROOT / 'runs/dev-pilot-2026-12-28/ready'
PILOT = READY / 'pilot.json'
RECIPE = dict(seconds=900, phases=['adapter'], weights=CHECKPOINT_SHA256, target=20, task_seconds=240)


def worker(phase):
    return 'fastcycle.adapter_worker'


def model_files():
    return resolve_model(MODEL, CHECKPOINT.parent.name)


def inputs(run):
    result = [
        ROOT / 'fastcycle' / name
        for name in (
            'adapter.py',
            'calculation.py',
            'evidence.py',
            'campaign.py',
            'adapter_worker.py',
            'decoding.py',
            'select_worker.py',
            'selection.py',
            'alignment.py',
            'align_data.py',
        )
    ]
    result.extend(
        [
            ROOT / 'wording/design.py',
            ROOT / 'reports/adapter-2026-12-29/PROTOCOL.md',
            REFERENCE,
            PILOT,
            DEV,
            run / 'requests.json',
            *model_files().inputs,
        ]
    )
    for src in SOURCES:
        result.extend(files(src))
    for name in PROFILES:
        result.extend([READY / name / 'plan.json', READY / name / 'responses.jsonl'])
    return result


def suites():
    tasks = load_tasks(DEV)
    pilot = load_tasks(PILOT)
    need(
        sha(DEV) == DEV_SHA256 and pilot == select(tasks) and sha(PILOT) == read(REFERENCE)['suite_sha256'],
        'Suite drift',
    )
    ids = {(t['source'], t['id']) for t in pilot}
    other = [t for t in tasks if (t['source'], t['id']) not in ids and t['kind'] != 'external']
    need(
        len(pilot) == 52 and len(other) == 1021 and not any(t.get('system') for t in tasks),
        'Invalid coverage',
    )
    return pilot, other


def prepare(run):
    f = model_files()
    need(sha(f.weights) == CHECKPOINT_SHA256 and validate_weights(f) == 97536768, 'Checkpoint drift')
    replay()
    pilot, other = suites()
    requests = [prompt_for(t) for t in pilot + other]
    tok = load_tokenizer(f)
    for t, r in zip(pilot + other, requests, strict=True):
        q, contract = split_request(r)
        need(q == t['prompt'] and bool(contract) == (t['kind'] != 'external'), 'Request mismatch')
        need(len(tok.encode('<bos><question>\n' + r + '\n<answer>\n').ids) < 1024, 'Request overflow')
    write(run / 'requests.json', requests)
    return dict(pilot=len(pilot), other=len(other), requests_sha256=sha(run / 'requests.json'))


def analyze(tasks, rows, tok, evidence):
    scorer = legacy_scorer()
    total = Counter()
    sources = defaultdict(Counter)
    families = defaultdict(Counter)
    methods = defaultdict(Counter)
    prior = []
    assisted = []
    for task, row in zip(tasks, rows, strict=True):
        request = prompt_for(task)
        q, contract = split_request(request)
        options = displayed(q) if contract else []
        need(row['method'] == ('choice' if options else 'greedy'), 'Wrong mode')
        extra = support(q, evidence) if contract and not options else None
        need(
            row['assistance'] == (extra[0] if extra else None)
            and row['answer'] == (final(extra[1], contract) if extra else row['native']),
            'Helper drift',
        )
        need(
            row['budget'] == 1024 - len(tok.encode('<bos><question>\n' + request + '\n<answer>\n').ids)
            and 0 < row['seconds'] < 240,
            'Bad limits',
        )
        for k in ('answer', 'native'):
            need(len(tok.encode(row[k]).ids) <= row['budget'], 'Context limit')
        before, after = (grade(task, row[k], scorer)['correct'] for k in ('native', 'answer'))
        need((before is None) == (after is None) == (task['kind'] == 'external'), 'Denominator drift')
        prior.append(before)
        assisted.append(after)
        stats = dict(
            attempted=1,
            scored=int(before is not None),
            native=int(bool(before)),
            correct=int(bool(after)),
            changed=int(row['native'] != row['answer']),
        )
        for g in (
            total,
            sources[task['source']],
            families[EVALUATION_SOURCE_FAMILY[task['source']]],
            methods[row['assistance'] or row['method']],
        ):
            g.update(stats)
    return dict(
        totals=total,
        paired=pairs(prior, assisted),
        by_source=sources,
        by_family=families,
        by_method=methods,
        median_ms=round(1000 * median(r['seconds'] for r in rows), 3),
    ), assisted


def report(run, plan, timings):
    replay()
    pilot, other = suites()
    requests = read(run / 'requests.json')
    need(requests == [prompt_for(t) for t in pilot + other], 'Unexpected inputs')
    meta = read(run / 'adapter.json')
    path = run / 'predictions.jsonl'
    need(
        sha(path) == meta['journal']
        and meta['weights'] == CHECKPOINT_SHA256
        and math.isfinite(meta['seconds']),
        'Journal drift',
    )
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    need([r['index'] for r in rows] == list(range(len(requests))), 'Order drift')
    tok = load_tokenizer(model_files())
    evidence = Evidence(*(records(tok, s) for s in SOURCES))
    primary, results = analyze(pilot, rows[:52], tok, evidence)
    secondary, _ = analyze(other, rows[52:], tok, evidence)
    need(primary['totals']['scored'] == 43 and secondary['totals']['scored'] == 1021, 'Coverage')
    comparison = {}
    for name in PROFILES:
        control = journal(READY / name, read(REFERENCE)['models'][name])
        comparison[name] = pairs([r['grade']['correct'] for r in control], results)
    return dict(
        pilot=primary,
        other=secondary,
        paired_vs=comparison,
        target_reached=primary['totals']['correct'] >= 20,
        performance=meta,
    )
