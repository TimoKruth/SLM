"""Check agreement and correct counts of the option-only adapter against the shared model."""

import json
import math
from collections import Counter, defaultdict

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import legacy_scorer
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import check_weights, pairs, read

from . import study_joint_eval as joint
from .consistency import batches
from .option_data import build
from .option_inference import select
from .options import parse_options
from .study_exam import development
from .study_grounding_eval import breadth
from .study_joint_speed import EVAL, EVIDENCE
from .study_options_eval import selected

RECIPE = dict(
    seconds=1320,
    phases=['consistency'],
    rank=16,
    depth=4,
    parameters=475136,
    updates=4800,
    seed=30122031,
    lr=1.5e-4,
    warmup=200,
    reservoir=16000,
    task_seconds=60,
    endpoint='3235473b59b23bb14e010455798c2ef6dfc55aef780cff679169a30bac61cfe1',
)


def worker(phase):
    return 'fastcycle.consistency_worker'


def inputs(run):
    return (
        joint.inputs(EVAL)
        + [
            ROOT / 'fastcycle' / (f + '.py')
            for f in (
                'study_joint_eval',
                'study_joint_speed',
                'study_options_eval',
                'consistency',
                'consistency_worker',
                'low_rank',
            )
        ]
        + [
            EVIDENCE,
            ROOT / 'reports/overnight-2026-12-30/CONSISTENCY.md',
            EVAL / 'breadth.jsonl',
            run / 'prompts.json',
            run / 'batches.npz',
        ]
    )


def prepare(run):
    evidence = read(EVIDENCE)
    need(
        sha(joint.WEIGHTS) == RECIPE['endpoint'] == evidence['training']['training']['weights']
        and sha(EVAL / 'breadth.jsonl') == evidence['journals']['breadth']['sha256'],
        'Baseline drift',
    )
    tok = load_tokenizer(joint.training.parent())
    need(tok.encode('<answer>\n').ids == [4, 203] and tok.token_to_id('<eos>') == 2, 'Unexpected tokenizer')
    prompts = list(selected(development(), tok).values())
    need(len(prompts) == 723, 'Changed coverage')
    write(run / 'prompts.json', prompts)
    info = build(run, tok, dict(RECIPE, updates=RECIPE['updates'] // 2))
    positions = examples = steps = 0
    for ids, labels in batches(run):
        need(np.array_equal(*np.split(labels[:, 0], 2)) and ids.size == 2048, 'Invalid paired batch')
        positions += int(np.count_nonzero(ids))
        examples += len(ids) // 2
        steps += 1
    need(
        steps == RECIPE['updates'] and positions == 2 * info['positions'] and examples == info['examples'],
        'Wrong totals',
    )
    return dict(training=info, positions=positions, questions=len(prompts))


def rate(step):
    fraction = max(0, (step - RECIPE['warmup']) / (RECIPE['updates'] - RECIPE['warmup']))
    return RECIPE['lr'] * min(step / RECIPE['warmup'], 1.0) * (0.55 + 0.45 * math.cos(math.pi * fraction))


def check_training(run, timings):
    meta = read(run / 'final.json')
    folder = run / 'adapter'
    path = folder / 'adapter.safetensors'
    log = folder / 'steps.jsonl'
    need(
        sha(path) == meta['weights']
        and sha(log) == meta['journal']
        and sha(run / 'answers.jsonl') == meta['answers'],
        'Output drift',
    )
    check_weights(path)
    with path.open('rb') as stream:
        header = json.loads(stream.read(int.from_bytes(stream.read(8), 'little')))
    params = {k: v for k, v in header.items() if k != '__metadata__'}
    need(
        len(params) == 6 * RECIPE['depth']
        and all(k.endswith(('.left', '.right')) for k in params)
        and sum(math.prod(v['shape']) for v in params.values()) == meta['parameters'] == RECIPE['parameters'],
        'Unexpected weights',
    )
    history = [json.loads(line) for line in log.read_bytes().splitlines()]
    need(
        len(history) == timings['consistency']['observed_training_steps'] == RECIPE['updates']
        and history[-1] == meta['last'],
        'Incomplete training',
    )
    tokens = targets = elapsed = 0
    for i, (r, (ids, labels)) in enumerate(zip(history, batches(run), strict=True), 1):
        tokens += int(np.count_nonzero(ids))
        targets += len(labels)
        need(
            r['step'] == i
            and r['lr'] == rate(i)
            and r['tokens'] == tokens
            and r['targets'] == targets
            and r['elapsed'] > elapsed
            and all(math.isfinite(r[k]) for k in ('loss', 'norm', 'elapsed')),
            'Bad update',
        )
        elapsed = r['elapsed']
    return meta


def report(run, plan, timings):
    meta = check_training(run, timings)
    dev = development()
    tok = load_tokenizer(joint.training.parent())
    requests = selected(dev, tok)
    need(read(run / 'prompts.json') == list(requests.values()), 'Unknown prompts')
    base = [json.loads(line)['routed'] for line in (EVAL / 'breadth.jsonl').read_bytes().splitlines()]
    adapter = [json.loads(line) for line in (run / 'answers.jsonl').read_bytes().splitlines()]
    need(
        len(adapter) == len(requests)
        and all(r['index'] == i and 0 < r['seconds'] < RECIPE['task_seconds'] for i, r in enumerate(adapter)),
        'Incomplete evaluation',
    )
    scorer = legacy_scorer()
    outcomes = {}
    metrics = {}
    for name, rows in [('joint', [base[i] for i in requests]), ('adapter', adapter)]:
        picks = {}
        metrics[name] = {}
        for mode in ('forward', 'reverse', 'mean'):
            outputs = base.copy()
            picks[mode] = []
            for (i, p), row in zip(requests.items(), rows, strict=True):
                parsed = parse_options(p)
                index = select(row['scores'], len(parsed.answers), mode)
                picks[mode].append(index)
                text = parsed.answers[index]
                outputs[i] = dict(
                    generated=text, generated_tokens=len(tok.encode(text).ids), stop_reason='option'
                )
                if name == 'joint' and mode == 'mean':
                    need(text == base[i]['generated'], 'Changed baseline')
            summary, hits = breadth(dev, outputs, scorer)
            metrics[name][mode] = summary['correct']
            if mode == 'mean':
                outcomes[name] = [hits[i] for i in requests]
                by_kind = defaultdict(Counter)
                for i, p in requests.items():
                    by_kind[parse_options(p).kind].update(tasks=1, correct=hits[i])
                metrics[name].update(by_kind=by_kind, option_correct=sum(outcomes[name]))
        metrics[name]['disagree'] = sum(
            a != b for a, b in zip(picks['forward'], picks['reverse'], strict=True)
        )
    need(metrics['joint']['mean'] == 434, 'Changed score')
    return dict(
        coverage=plan['coverage'],
        training=meta,
        metrics=metrics,
        paired=pairs(outcomes['joint'], outcomes['adapter']),
    )
