"""Measure semantic answer agreement when the internal candidate ordering changes."""

import json
from collections import Counter, defaultdict
from statistics import median

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import legacy_scorer
from screening.prepare import DEV, need
from slm.artifacts import load_tokenizer
from tools.screen_report import pairs, read

from . import study_options as training
from .option_inference import parent_inputs, select
from .options import encode_options, parse_options
from .run import audit
from .study_exam import BASE, development
from .study_grounding_eval import breadth

TRAIN = ROOT / 'runs/options-guarded-2026-12-30'
RECIPE = dict(
    seconds=900,
    phases=['options_eval'],
    arms=['likelihood', *training.RECIPE['arms']],
    depth=training.RECIPE['depth'],
    task_seconds=60,
    training='a1e61e1edbaeb2f5769352cc383f7ddc996103ee9c2507d328404ba0ca6ea65d',
)


def worker(phase):
    return 'fastcycle.option_eval_worker'


def weights(arm):
    return training.parent().weights if arm == 'likelihood' else TRAIN / arm / 'ranker.safetensors'


def inputs(run):
    result = [
        ROOT / 'fastcycle' / (name + '.py')
        for name in (
            'option_eval_worker',
            'option_inference',
            'study_options',
            'study_exam',
            'study_grounding_eval',
            'study_grounding',
            'grounding_data',
            'evidence',
        )
    ]
    for arm in training.RECIPE['arms']:
        result.extend([weights(arm), TRAIN / arm / 'steps.jsonl', TRAIN / arm / 'trained.json'])
    return (
        result
        + training.inputs(TRAIN)
        + [
            DEV,
            BASE,
            ROOT / 'tools/diagnose_reference_pilot.py',
            TRAIN / 'plan.json',
            TRAIN / 'authorization.json',
            TRAIN / 'status.json',
            TRAIN / 'performance/options/timings.json',
            run / 'requests.json',
        ]
    )


def selected(dev, tok):
    return {i: t['prompt'] for i, (t, _) in enumerate(dev) if encode_options(tok, parse_options(t['prompt']))}


def prepare(run):
    previous = audit(training, TRAIN, RECIPE['training'])
    hashes = {arm: sha(weights(arm)) for arm in RECIPE['arms']}
    need(all(hashes[k] == v['weights'] for k, v in previous['arms'].items()), 'Endpoint mismatch')
    tok = load_tokenizer(training.parent())
    prompts = list(selected(development(), tok).values())
    counts = Counter()
    for q in prompts:
        p = parse_options(q)
        parent_inputs(tok, q, p)
        counts[p.kind] += 1
    need(len(prompts) == 723, 'Coverage drift')
    write(run / 'requests.json', prompts)
    return dict(weights=hashes, items=len(prompts), by_kind=counts)


def load(run, arm, count, journals):
    path = run / (arm + '.jsonl')
    need(sha(path) == journals[arm]['sha256'] and journals[arm]['count'] == count, 'Journal drift')
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    need(len(rows) == count, 'Incomplete pass')
    for i, r in enumerate(rows):
        need(r['index'] == i and 0 <= r['seconds'] < RECIPE['task_seconds'], 'Order or timing mismatch')
    return rows


def answers(dev, requests, rows, mode, tok):
    result = [r for _, r in dev]
    choices = []
    for (i, p), r in zip(requests.items(), rows, strict=True):
        parsed = parse_options(p)
        selected_id = select(r['scores'], len(parsed.answers), mode)
        choices.append(selected_id)
        value = parsed.answers[selected_id]
        result[i] = dict(
            generated=value, generated_tokens=len(tok.encode(value).ids), stop_reason='selection'
        )
    return result, choices


def report(run, plan, timings):
    trained = audit(training, TRAIN, RECIPE['training'])
    tok = load_tokenizer(training.parent())
    dev = development()
    requests = selected(dev, tok)
    need(read(run / 'requests.json') == list(requests.values()), 'Prompt drift')
    journals = read(run / 'journals.json')
    data = {arm: load(run, arm, len(requests), journals) for arm in RECIPE['arms']}
    scorer = legacy_scorer()
    outcomes = {}
    metrics = {}
    order_stats = {}

    def evaluate(name, rows):
        summary, hits = breadth(dev, rows, scorer)
        by_kind = defaultdict(Counter)
        for i, p in requests.items():
            by_kind[parse_options(p).kind].update(tasks=1, correct=hits[i])
        summary.update(by_kind=by_kind, routed_correct=sum(hits[i] for i in requests), routed=len(requests))
        metrics[name] = summary
        outcomes[name] = hits

    evaluate('original', [r for _, r in dev])
    need(metrics['original']['correct'] == 293, 'Baseline changed')
    for arm, rows in data.items():
        modes = ['likelihood'] if arm == 'likelihood' else ['forward', 'reverse', 'mean']
        picks = {}
        for mode in modes:
            output, picks[mode] = answers(dev, requests, rows, mode, tok)
            evaluate(arm if mode in ('likelihood', 'mean') else arm + '_' + mode, output)
        if 'reverse' in picks:
            same = [a == b for a, b in zip(picks['forward'], picks['reverse'], strict=True)]
            order_stats[arm] = dict(
                agree=sum(same),
                disagree=len(same) - sum(same),
                agree_correct=sum(outcomes[arm][i] for i, ok in zip(requests, same, strict=True) if ok),
            )
    comparisons = {
        f'{b}_vs_{a}': pairs(outcomes[a], outcomes[b])
        for a, b in [
            ('original', 'likelihood'),
            ('original', 'ordered'),
            ('original', 'shuffled'),
            ('ordered', 'shuffled'),
            ('likelihood', 'ordered'),
            ('likelihood', 'shuffled'),
        ]
    }
    return dict(
        training=trained,
        metrics=metrics,
        paired=comparisons,
        order=order_stats,
        median_ms={arm: round(1000 * median(r['seconds'] for r in rows), 3) for arm, rows in data.items()},
        journals=journals,
    )
