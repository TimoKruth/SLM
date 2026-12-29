"""One answer-only training cycle and two predeclared evaluations."""

import json
import math
from collections import Counter, defaultdict
from statistics import median

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import grade, legacy_scorer, load_tasks, prompt_for
from prompt_study.study import PILOT as REFERENCE
from prompt_study.study import PROFILES, journal, replay
from screening.prepare import CHECKPOINT, CHECKPOINT_SHA256, DEV, MODEL, SEED, UPDATES, need
from slm.artifacts import load_tokenizer, resolve_model, validate_weights
from slm.breadth import EVALUATION_SOURCE_FAMILY
from tools.screen_report import check_weights, evaluate, pairs, read
from wording.design import PRIOR

from .align_data import build_batches

READY = ROOT / 'runs/dev-pilot-2026-12-28/ready'
PILOT = READY / 'pilot.json'
RECIPE = dict(
    seconds=2400,
    phases=['F-train', 'pilot', 'original'],
    updates=UPDATES,
    seed=SEED,
    lr=3e-5,
    warmup=100,
    batch_size=2,
    context=1024,
    precision='fp32',
    parent=CHECKPOINT_SHA256,
)


def worker(phase):
    return 'fastcycle.align_worker'


def inputs(run):
    result = [
        ROOT / 'fastcycle/align_data.py',
        ROOT / 'fastcycle/align_worker.py',
        ROOT / 'wording/design.py',
        ROOT / 'reports/alignment-2026-12-29/PROTOCOL.md',
        REFERENCE,
        PILOT,
        PRIOR / 'draws.json',
        DEV,
        run / 'F.npy',
        *resolve_model(MODEL, CHECKPOINT.parent.name).inputs,
    ]
    for name in PROFILES:
        result.extend([READY / name / 'plan.json', READY / name / 'responses.jsonl'])
    return result


def prepare(run):
    need(sha(CHECKPOINT) == CHECKPOINT_SHA256, 'Parent changed')
    references = replay()
    need(
        [references[k]['counts']['published_correct'] for k in PROFILES] == [6, 23, 25], 'Reference mismatch'
    )
    return build_batches(run)


def training(run, plan, timings):
    folder = run / 'F'
    log = folder / 'steps.jsonl'
    final = read(folder / 'trained.json')
    files = resolve_model(folder, 'checkpoint-0001000')
    need(
        sha(files.weights) == final['weights']
        and sha(files.tokenizer) == sha(MODEL / 'tokenizer.json')
        and validate_weights(files) == 97536768
        and sha(log) == final['steps_sha256'],
        'Training evidence drift',
    )
    check_weights(files.weights)
    ids, mask = np.load(run / 'F.npy', allow_pickle=False)
    need(
        ids.shape == mask.shape == (2000, 1025) and np.all(mask <= 1) and np.all(mask[ids == 2] == 1),
        'Invalid batches',
    )
    history = [json.loads(line) for line in log.read_bytes().splitlines()]
    need(len(history) == timings['F-train']['observed_training_steps'] == 1000, 'Missing updates')
    tokens = targets = 0
    elapsed = 0
    for i, step in enumerate(history, 1):
        tokens += int(np.count_nonzero(ids[2 * i - 2 : 2 * i, 1:]))
        targets += int(mask[2 * i - 2 : 2 * i, 1:].sum())
        need(
            step['step'] == i
            and step['tokens'] == tokens
            and step['targets'] == targets
            and step['lr'] == 3e-5 * min(i / 100, 1)
            and all(math.isfinite(step[k]) for k in ('loss', 'norm', 'elapsed'))
            and step['elapsed'] > elapsed,
            'Bad update',
        )
        elapsed = step['elapsed']
    total = plan['coverage']['total']
    need(
        all(final[k] == v for k, v in step.items())
        and tokens == total['tokens']
        and targets == total['targets'],
        'Bad endpoint',
    )
    return dict(
        updates=len(history),
        tokens=tokens,
        targets=targets,
        weights=final['weights'],
        steps_sha256=sha(log),
        seconds=round(elapsed, 3),
        tokens_per_second=round(tokens / elapsed, 2),
    )


def pilot(run, scorer):
    folder = run / 'F'
    path = folder / 'pilot.jsonl'
    meta = read(folder / 'pilot.json')
    need(sha(path) == meta['journal'] and meta['completed'] == 52, 'Pilot drift')
    tasks = load_tasks(PILOT)
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    tok = load_tokenizer(resolve_model(folder))
    counts = Counter()
    families = defaultdict(Counter)
    sources = defaultdict(Counter)
    outcomes = []
    for t, r in zip(tasks, rows, strict=True):
        need((t['id'], t['source']) == (r['id'], r['source']), 'Unpaired pilot item')
        budget = 1024 - len(tok.encode('<bos><question>\n' + prompt_for(t) + '\n<answer>\n').ids)
        need(
            r['budget'] == budget
            and 0 <= r['tokens'] <= budget
            and r['stop'] == ('token_limit' if r['tokens'] == budget else 'special_token'),
            'Budget mismatch',
        )
        metric = grade(t, r['text'], scorer)
        need(r['metrics'] == metric, 'Grading drift')
        outcomes.append(metric['correct'])
        values = dict(
            attempted=1,
            scored=int(metric['correct'] is not None),
            correct=int(bool(metric['correct'])),
            format_errors=int(metric['status'] == 'format_error'),
            tokens=r['tokens'],
            cutoffs=int(r['tokens'] == budget),
        )
        for group in (counts, families[EVALUATION_SOURCE_FAMILY[t['source']]], sources[t['source']]):
            group.update(values)
    need(counts['scored'] == 43 and counts['attempted'] == 52, 'Coverage mismatch')
    prior = read(REFERENCE)
    replay()
    comparisons = {}
    for name in PROFILES:
        other = journal(READY / name, prior['models'][name])
        comparisons[name] = pairs([r['grade']['correct'] for r in other], outcomes)
    return dict(
        **meta,
        totals=counts,
        by_family=families,
        by_source=sources,
        paired_vs=comparisons,
        median_first_token_ms=round(1000 * median(r['first_token_seconds'] for r in rows), 3),
    )


def report(run, plan, timings):
    train = training(run, plan, timings)
    scorer = legacy_scorer()
    matched = pilot(run, scorer)
    original, _ = evaluate(run / 'F', 'original', load_tasks(DEV), scorer)
    rows = [json.loads(line) for line in (run / 'F/original.jsonl').read_bytes().splitlines()]
    need(all(r['budget'] == 256 for r in rows), 'Unexpected original output cap')
    original['median_first_token_ms'] = round(1000 * median(r['first_token_seconds'] for r in rows), 3)
    return dict(
        training=train,
        pilot=matched,
        original=original,
        pilot_improved=matched['totals']['correct'] > 6,
        original_retained=original['totals']['correct'] >= 315,
        reached_stronger_reference_count=matched['totals']['correct'] >= 25,
    )
