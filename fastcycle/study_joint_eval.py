"""Single-backbone development test with an explicit causal ablation."""

import json
from collections import Counter, defaultdict
from statistics import median

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import legacy_scorer
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import pairs, read

from . import study_joint as training
from . import study_reader_eval as reader
from .joint_inference import method, validate
from .run import audit, verify
from .study_exam import development
from .study_grounding_eval import breadth, interval

TRAIN = ROOT / 'runs/joint-2026-12-30'
WEIGHTS = TRAIN / 'model/joint.safetensors'
RECIPE = dict(
    seconds=1200,
    phases=['joint_eval'],
    depth=training.RECIPE['depth'],
    training='87df9777c2efc880a0961b9750dda5ece4fa7d87c49dc0688a772d9b95e9cb46',
    task_seconds=60,
    free=64,
    breadth=256,
)


def worker(phase):
    return 'fastcycle.joint_eval_worker'


def inputs(run):
    result = [
        ROOT / 'fastcycle' / (name + '.py')
        for name in (
            'joint_eval_worker',
            'joint_inference',
            'study_joint',
            'study_reader_eval',
            'reader_inference',
            'option_inference',
            'study_grounding_eval',
            'grounding_data',
            'study_exam',
            'study_grounding',
            'evidence',
        )
    ]
    return (
        result
        + training.inputs(TRAIN)
        + reader.baseline.inputs(reader.BASE)
        + [
            TRAIN / 'plan.json',
            TRAIN / 'status.json',
            TRAIN / 'authorization.json',
            TRAIN / 'performance/joint/timings.json',
            TRAIN / 'model/steps.jsonl',
            TRAIN / 'model/trained.json',
            WEIGHTS,
            run / 'requests.json',
            reader.BASE / 'plan.json',
            reader.BASE / 'original-free.jsonl',
            reader.REF,
        ]
    )


def prepare(run):
    verify(reader.baseline, reader.BASE, reader.RECIPE['baseline'])
    trained = audit(training, TRAIN, RECIPE['training'])
    tok = load_tokenizer(training.parent())
    prompts = reader.baseline.generation()
    need(prompts == read(reader.BASE / 'generation.json'), 'Prompt drift')
    counts = {section: Counter(method(tok, q) for q in values) for section, values in prompts.items()}
    need(counts['free'] == {'span': 448} and sum(counts['breadth'].values()) == 1021, 'Routing drift')
    write(run / 'requests.json', prompts)
    return dict(weights=trained['training']['weights'], routing=counts)


def load(run, section, prompts, meta, tok):
    path = run / (section + '.jsonl')
    need(sha(path) == meta['sha256'] and meta['count'] == len(prompts), 'Journal drift')
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    for i, (prompt, row) in enumerate(zip(prompts, rows, strict=True)):
        need(row['index'] == i, 'Order drift')
        for mode in ('direct', 'routed'):
            r = row[mode]
            validate(tok, prompt, r, RECIPE[section], mode == 'routed')
            need(r['seconds'] < RECIPE['task_seconds'], 'Task deadline')
        if row['routed']['method'] == 'causal':
            need(row['direct'] == row['routed'], 'Different causal fallback')
    return rows


def report(run, plan, timings):
    trained = audit(training, TRAIN, RECIPE['training'])
    tok = load_tokenizer(training.parent())
    requests = read(run / 'requests.json')
    need(requests == reader.baseline.generation(), 'Request drift')
    journals = read(run / 'journals.json')
    raw = {s: load(run, s, p, journals[s], tok) for s, p in requests.items()}
    items = read(reader.baseline.TRAIN / 'pairs.json')
    keys = read(reader.baseline.TRAIN / 'keys.json')
    dev = development()
    scorer = legacy_scorer()
    original = reader.baseline.load(reader.BASE, 'original', 'free', 448, read(reader.REF)['journals'])
    outcomes = {}
    metrics = {}
    for name in ('original', 'direct', 'routed'):
        if name == 'original':
            free = original
            broad = [r for _, r in dev]
        else:
            free = [r[name] for r in raw['free']]
            broad = [r[name] for r in raw['breadth']]
        reading, hits, both = reader.reading(items, keys, free, tok)
        summary, regular = breadth(dev, broad, scorer)
        by_method = defaultdict(Counter)
        for r, hit in zip(raw['breadth'], regular, strict=True):
            by_method[r['routed']['method']].update(tasks=1, correct=hit)
        summary.update(by_route=by_method)
        metrics[name] = dict(reading=reading, breadth=summary)
        if name != 'original':
            metrics[name]['latency'] = {
                k: dict(
                    total_seconds=round(sum(r['seconds'] for r in rows), 3),
                    median_first_ms=round(1000 * median(r['first_token_seconds'] for r in rows), 3),
                    median_answer_ms=round(1000 * median(r['seconds'] for r in rows), 3),
                )
                for k, rows in [('free', free), ('breadth', broad)]
            }
        outcomes[name] = dict(free=hits, both=both, breadth=regular)
    need(
        sum(outcomes['original']['free']) == 63 and sum(outcomes['original']['breadth']) == 293,
        'Baseline drift',
    )
    paired = {}
    for first, second in [('original', 'direct'), ('original', 'routed'), ('direct', 'routed')]:
        a, b = outcomes[first], outcomes[second]
        paired[second + '_vs_' + first] = dict(
            **{k: pairs(a[k], b[k]) for k in a}, free_delta_pp_95pct=interval(keys, a['free'], b['free'])
        )
    return dict(training=trained, metrics=metrics, paired=paired, journals=journals)
