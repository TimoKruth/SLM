"""Finite two-seed follow-up on fact repetition, interleaving and instruction variation."""

import json
import math
from collections import Counter

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import legacy_scorer, normalized
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import check_weights, read

from . import recall_data as data
from . import study_learning as first
from .learning_data import FACT_HEADER
from .study_compact import outputs
from .study_depth import baseline
from .study_exam import development
from .study_grounding_eval import breadth
from .study_joint import parent

ARMS = [k + '1' for k in data.KINDS] + [k + '2' for k in reversed(data.KINDS)]
RECIPE = dict(
    arms=ARMS,
    seeds=data.SEEDS,
    seconds=1200,
    phases=['recall'],
    updates=960,
    rank=16,
    depth=6,
    peak=3e-4,
    base=first.gap.BASE,
    parameters=712704,
    end=first.END,
)


def worker(phase):
    return 'fastcycle.recall_worker'


def inputs(run):
    return first.inputs(run) + [
        first.REPORTS / 'RECALL_PROTOCOL.md',
        *(
            ROOT / 'fastcycle' / f'{name}.py'
            for name in ('recall_data', 'recall_worker', 'study_learning', 'low_rank')
        ),
    ]


def fact_dev():
    tasks = development()
    ids = [i for i, (t, _) in enumerate(tasks) if t['prompt'].startswith(FACT_HEADER)]
    need(len(ids) == 30, 'Factual route drift')
    return ids, [tasks[i] for i in ids]


def prepare(run):
    first.prepare(run)
    tok = load_tokenizer(parent())
    qs, ys = data.recover(tok)
    items = data.training_table(tok, qs, ys)
    facts = fact_dev()[0]
    for name in ARMS:
        counts = Counter()
        for ids, mode in data.schedule(*spec(name)):
            counts.update(ids)
            need(len(set(ids)) == data.BATCH and 0 <= mode < len(items), 'Invalid batch')
        need(counts == dict.fromkeys(range(240), 32), 'Mismatched exposures')
    return dict(training=240, omitted=96, recall=len(qs), development=len(facts), draws=7680)


def spec(name):
    need(name in ARMS, 'Unknown recall recipe')
    return name[:-1], data.SEEDS[int(name[-1]) - 1]


def rate(i):
    frac = max(0, (i - 60) / (RECIPE['updates'] - 60))
    return RECIPE['peak'] * min(1, i / 60) * (0.55 + 0.45 * math.cos(math.pi * frac))


def check_training(folder, item, items):
    path = folder / 'adapter.safetensors'
    log = folder / 'steps.jsonl'
    need(sha(path) == item['weights'] and sha(log) == item['steps'], 'Changed endpoint')
    check_weights(path)
    with path.open('rb') as stream:
        _, header = first.prior.tensor_index(stream)
    need(
        sum(math.prod(v['shape']) for v in header.values()) == RECIPE['parameters']
        and len(header) == 36
        and all(k.endswith(('.left', '.right')) for k in header),
        'Unexpected adapter size',
    )
    elapsed = tokens = targets = 0
    losses = []
    for i, (line, (x, y, indices, frame)) in enumerate(
        zip(log.read_bytes().splitlines(), data.batches(items, *spec(folder.name)), strict=True), 1
    ):
        row = json.loads(line)
        tokens += int(np.count_nonzero(x[:, 1:]))
        targets += int(y.sum())
        need(
            row['step'] == i
            and row['indices'] == indices
            and row['frame'] == frame
            and row['tokens'] == tokens
            and row['targets'] == targets
            and row['lr'] == rate(i)
            and math.isfinite(row['loss'])
            and 0 <= row['norm'] < math.inf
            and row['seconds'] > elapsed,
            'Training trace changed',
        )
        elapsed = row['seconds']
        losses.append(row['loss'])
    need(len(losses) == RECIPE['updates'] and elapsed == item['train_seconds'], 'Incomplete training')
    return dict(
        tokens=tokens,
        targets=targets,
        mean_loss=[round(float(np.mean(losses[j : j + 160])), 5) for j in range(0, len(losses), 160)],
    )


def metrics(rows, answers, seed):
    need(
        len(rows) == len(answers) == 576
        and all(
            r['method'] == 'causal'
            and r['generated_tokens'] <= 16
            and (r['generated_tokens'] == 16) == (r['stop_reason'] == 'token_limit')
            for r in rows
        ),
        'Bad factual probe',
    )
    hits = [
        int(r['stop_reason'] == 'complete' and normalized(r['generated']) == normalized(y))
        for r, y in zip(rows, answers, strict=True)
    ]
    score = dict(
        original=sum(hits[:240]),
        instruction=sum(hits[240:480]),
        omitted=sum(hits[480:]),
        first96=sum(hits[:96]),
        instruction96=sum(hits[240:336]),
        cutoffs=sum(r['stop_reason'] == 'token_limit' for r in rows),
    )
    if seed is not None:
        score['groups'] = [sum(hits[i] for i in group) for group in data.group_ids(seed)]
    return score, hits


def report(run, plan, timings):
    from tools.screen_report import pairs

    results = read(run / 'results.json')
    need(
        read(run / 'status.json')['deadline'] <= first.END
        and set(results) == {'start', *ARMS}
        and timings['recall']['observed_training_steps'] == len(ARMS) * RECIPE['updates'],
        'Incomplete training',
    )
    tok = load_tokenizer(parent())
    qs, answers = data.recover(tok)
    items = data.training_table(tok, qs, answers)
    idx, dev = fact_dev()
    control = baseline()
    scorer = legacy_scorer()
    base = breadth(development(), control, scorer)[0]
    fact_base = breadth(dev, [control[i] for i in idx], scorer)[0]
    need(base['correct'] == 434 and fact_base['correct'] == 0, 'Unexpected shared control')
    stats = {}
    success = {}
    for name in ['start', *ARMS]:
        item = results[name]
        folder = run / name
        rows, elapsed = outputs(folder / 'recall.jsonl', 576, item['probe'])
        score, success[name] = metrics(rows, answers, None if name == 'start' else spec(name)[1])
        score.update(probe_seconds=round(elapsed, 4), development=434, dev_facts=0)
        if name != 'start':
            score['training'] = check_training(folder, item, items)
            rows, t = outputs(folder / 'development.jsonl', 30, item['dev'])
            need(all(r['method'] == 'causal' for r in rows), 'Wrong route')
            correct = breadth(dev, rows, scorer)[0]['correct']
            score.update(
                dev_facts=correct,
                development=434 + correct,
                development_seconds=round(t, 4),
                dev_cutoffs=sum(r['stop_reason'] == 'token_limit' for r in rows),
            )
        stats[name] = score
    contrasts = {}
    for seed in ('1', '2'):
        for new, base in [
            ('spaced', 'blocked'),
            ('varied', 'spaced'),
            ('spaced', 'start'),
            ('varied', 'start'),
        ]:
            a = base if base == 'start' else base + seed
            b = new + seed
            contrasts[b + '_vs_' + a] = {
                k: pairs(success[a][lo:hi], success[b][lo:hi])
                for k, lo, hi in [('original', 0, 240), ('instruction', 240, 480), ('omitted', 480, 576)]
            }
    return dict(coverage=plan['coverage'], training=results, metrics=stats, paired=contrasts)
