"""Compare complete endpoints to the frozen September journals on development only."""

import json
from collections import Counter, defaultdict
from statistics import median

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import legacy_scorer, normalized
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import pairs, read

from . import study_grounding_eval as baseline
from . import study_reader as training
from .reader_inference import route
from .run import audit
from .span_data import MAX_LENGTH
from .study_exam import development

TRAIN = ROOT / 'runs/reader-2026-12-30'
BASE = ROOT / 'runs/grounding-eval-2026-12-29'
REF = ROOT / 'reports/grounding-2026-12-29/aggregate.json'
RECIPE = dict(
    seconds=600,
    phases=['reader_eval'],
    arms=training.RECIPE['arms'],
    task_seconds=60,
    training='7fadae28a78b6b13c7d3fcc7c78c91e4d56a3a1b66a2bde2db96a66fc63edc73',
    baseline='c296bd741d0b2561bf87fb27ed00c680cd6ac88bc9c7ca79b368ddaa4b418f28',
)


def worker(phase):
    return 'fastcycle.reader_eval_worker'


def inputs(run):
    result = [
        ROOT / 'fastcycle' / n
        for n in (
            'study_reader.py',
            'study_grounding_eval.py',
            'reader_inference.py',
            'reader_eval_worker.py',
            'grounding_data.py',
        )
    ]
    for arm in RECIPE['arms']:
        result.extend(TRAIN / arm / n for n in ('steps.jsonl', 'trained.json', 'reader.safetensors'))
    return (
        result
        + training.inputs(TRAIN)
        + baseline.inputs(BASE)
        + [
            TRAIN / 'plan.json',
            TRAIN / 'authorization.json',
            TRAIN / 'status.json',
            TRAIN / 'performance/reader/timings.json',
            BASE / 'plan.json',
            BASE / 'original-free.jsonl',
            REF,
            run / 'requests.json',
        ]
    )


def selected(tok):
    prompts = read(BASE / 'generation.json')
    need(prompts == baseline.generation(), 'Development prompt drift')
    need(all(route(tok, p) for p in prompts['free']), 'Missing reading prompt')
    ids = [i for i, p in enumerate(prompts['breadth']) if route(tok, p)]
    return prompts['free'] + [prompts['breadth'][i] for i in ids], ids


def prepare(run):
    from .run import verify

    verify(baseline, BASE, RECIPE['baseline'])
    previous = audit(training, TRAIN, RECIPE['training'])
    weights = {k: v['weights'] for k, v in previous['arms'].items()}
    prompts, ids = selected(load_tokenizer(training.parent()))
    need(len(prompts) == 448 + len(ids) and len(ids) > 0, 'Incomplete selection')
    write(run / 'requests.json', prompts)
    return dict(weights=weights, free=448, breadth_routed=len(ids), breadth_total=1021)


def validated(run, arm, prompts, meta, tok):
    path = run / (arm + '.jsonl')
    need(sha(path) == meta['sha256'] and meta['count'] == len(prompts), 'Journal drift')
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    for i, (prompt, r) in enumerate(zip(prompts, rows, strict=True)):
        start, end = r['start'], r['end']
        need(
            r['index'] == i and 0 <= r['seconds'] < RECIPE['task_seconds'] and 0 <= end - start < MAX_LENGTH,
            'Invalid prediction',
        )
        item = route(tok, prompt)
        need(item.answer(start, end) == r['generated'] and r['generated'].strip(), 'Invalid extracted text')
        r.update(generated_tokens=len(tok.encode(r['generated']).ids), stop_reason='span')
    return rows


def reading(items, keys, rows, tok):
    sources = defaultdict(Counter)
    lengths = defaultdict(Counter)
    hits = []
    both = []
    need(len(rows) == 2 * len(items), 'Incomplete answers')
    for i, (item, key) in enumerate(zip(items, keys, strict=True)):
        group = sources[key['source']]
        fits = max(len(x) + len(y) + 1 for x, y in baseline.score_inputs(tok, item)) <= 256
        length = lengths['within_256' if fits else 'over_256']
        values = []
        for k, r in enumerate(rows[2 * i : 2 * i + 2]):
            value = normalized(r['generated'])
            target = normalized(item['options'][k ^ key['order']])
            hits.append(int(r['stop_reason'] != 'token_limit' and value == target))
            values.append(value)
        both.append(int(all(hits[-2:])))
        for bucket in (group, length):
            bucket.update(
                passages=1,
                questions=2,
                correct=sum(hits[-2:]),
                both=both[-1],
                same_response=int(values[0] == values[1]),
            )
    return (
        dict(correct=sum(hits), both=sum(both), tasks=len(hits), by_source=sources, by_length=lengths),
        hits,
        both,
    )


def report(run, plan, timings):
    trained = audit(training, TRAIN, RECIPE['training'])
    tok = load_tokenizer(training.parent())
    prompts, ids = selected(tok)
    need(read(run / 'requests.json') == prompts, 'Request drift')
    journals = read(run / 'journals.json')
    predictions = {arm: validated(run, arm, prompts, journals[arm], tok) for arm in RECIPE['arms']}
    items = read(baseline.TRAIN / 'pairs.json')
    keys = read(baseline.TRAIN / 'keys.json')
    dev = development()
    scorer = legacy_scorer()
    metrics = {}
    paired = {}
    ref = read(REF)
    need(ref['plan_sha256'] == RECIPE['baseline'], 'Baseline mismatch')
    original = baseline.load(BASE, 'original', 'free', 448, ref['journals'])
    outcomes = {}
    for arm, rows in {'original': original, **predictions}.items():
        all_rows = [r for _, r in dev]
        if arm != 'original':
            for j, r in zip(ids, rows[448:], strict=True):
                all_rows[j] = r
        direct, hits, both = reading(items, keys, rows[:448], tok)
        broad, regular = baseline.breadth(dev, all_rows, scorer)
        broad.update(routed=len(ids), routed_correct=sum(regular[j] for j in ids))
        metrics[arm] = dict(reading=direct, breadth=broad)
        if arm != 'original':
            metrics[arm]['median_answer_ms'] = round(1000 * median(r['seconds'] for r in rows), 3)
        outcomes[arm] = dict(free=hits, both=both, breadth=regular)
    need(
        sum(outcomes['original']['free']) == 63 and sum(outcomes['original']['breadth']) == 293,
        'Baseline drift',
    )
    for first, second in [('original', 'upper'), ('original', 'full'), ('upper', 'full')]:
        a, b = outcomes[first], outcomes[second]
        paired[second + '_vs_' + first] = dict(
            **{k: pairs(a[k], b[k]) for k in a},
            free_delta_pp_95pct=baseline.interval(keys, a['free'], b['free']),
        )
    return dict(training=trained, metrics=metrics, paired=paired, journals=journals)
