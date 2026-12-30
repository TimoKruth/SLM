"""One compact adapter for the open-answer fallback. No replication-panel inputs."""

import json
import math
import random
from collections import Counter, defaultdict

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import legacy_scorer
from screening.prepare import DATA, encode, fingerprint, need
from slm.artifacts import load_tokenizer
from tools.inspect_math_targets import target
from tools.screen_report import check_weights, pairs, read

from . import study_joint_eval as joint
from .align_data import loss_mask
from .joint_inference import method
from .study_exam import development
from .study_grounding_eval import breadth
from .study_joint_speed import EVAL, EVIDENCE

SOURCES = ('triviaqa', 'go_emotions', 'sciq', 'gsm8k', 'math', 'tabmwp')
RECIPE = dict(
    seconds=1800,
    phases=['fallback'],
    rank=16,
    depth=6,
    parameters=712704,
    updates=4800,
    seed=30122030,
    lr=2e-4,
    warmup=200,
    batch=8,
    width=256,
    task_seconds=60,
    endpoint='3235473b59b23bb14e010455798c2ef6dfc55aef780cff679169a30bac61cfe1',
)


def worker(phase):
    return 'fastcycle.fallback_worker'


def inputs(run):
    return joint.inputs(EVAL) + [
        ROOT / 'fastcycle/low_rank.py',
        ROOT / 'fastcycle/study_joint_eval.py',
        ROOT / 'fastcycle/study_joint_speed.py',
        ROOT / 'fastcycle/fallback_worker.py',
        EVIDENCE,
        ROOT / 'reports/overnight-2026-12-30/FALLBACK.md',
        EVAL / 'breadth.jsonl',
        run / 'prompts.json',
        run / 'data.npy',
    ]


def short(row):
    answer = row['answer'].strip()
    if row['source'] in ('math', 'gsm8k', 'tabmwp'):
        answer = target(dict(source=row['source'], reference=answer))
    return answer if answer and '\n' not in answer else None


def build(run, tok):
    held = set()
    pairs = set()
    pool = defaultdict(list)
    for name in ('confirmation.jsonl', 'records.jsonl'):
        with (DATA / name).open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['split'] != 'train':
                    held.add(row['group'])
                    pairs.add(fingerprint(row['prompt'], row['answer']))
                elif row['source'] in SOURCES:
                    need(name == 'records.jsonl' and row['original_split'] == 'train', 'Invalid provenance')
                    if answer := short(row):
                        pool[row['source']].append((row['group'], row['prompt'], row['answer'], answer))
    n = RECIPE['updates'] * RECIPE['batch']
    labels = list(SOURCES) * (n // len(SOURCES))
    rng = random.Random(RECIPE['seed'])
    rng.shuffle(labels)
    active = defaultdict(list)
    selected = set()
    groups = set()
    data = np.zeros((2, n, RECIPE['width']), dtype=np.uint16)
    for i, src in enumerate(labels):
        for _ in range(500):
            if not active[src]:
                active[src] = pool[src].copy()
                rng.shuffle(active[src])
            group, p, original, a = active[src].pop()
            if group in held or fingerprint(p, original) in pairs or fingerprint(p, a) in pairs:
                continue
            ids = encode(tok, p, a)
            if len(ids) > RECIPE['width']:
                continue
            mask = loss_mask(ids, tok)
            data[0, i, : len(ids)] = ids
            data[1, i, : len(ids)] = mask
            groups.add(group)
            selected.add(fingerprint(p, a))
            break
        else:
            raise ValueError('Insufficient eligible data')
    np.save(run / 'data.npy', data.reshape(2, -1, RECIPE['batch'], RECIPE['width']), allow_pickle=False)
    return dict(
        draws=Counter(labels),
        unique=len(selected),
        groups=len(groups),
        targets=int(data[1].sum()),
        positions=int(np.count_nonzero(data[0, :, 1:])),
    )


def select(tok):
    return {i: t['prompt'] for i, (t, _) in enumerate(development()) if method(tok, t['prompt']) == 'causal'}


def prepare(run):
    evidence = read(EVIDENCE)
    need(
        sha(joint.WEIGHTS) == RECIPE['endpoint'] == evidence['training']['training']['weights']
        and sha(EVAL / 'breadth.jsonl') == evidence['journals']['breadth']['sha256'],
        'Baseline drift',
    )
    tok = load_tokenizer(joint.training.parent())
    questions = list(select(tok).values())
    need(len(questions) == 157, 'Fallback coverage drift')
    write(run / 'prompts.json', questions)
    return dict(questions=len(questions), **build(run, tok))


def rate(step):
    fraction = max(0, (step - RECIPE['warmup']) / (RECIPE['updates'] - RECIPE['warmup']))
    return RECIPE['lr'] * min(step / RECIPE['warmup'], 1.0) * (0.55 + 0.45 * math.cos(math.pi * fraction))


def report(run, plan, timings):
    data = np.load(run / 'data.npy', allow_pickle=False)
    tokens = np.count_nonzero(data[0, :, :, 1:], axis=(1, 2)).cumsum()
    targets = data[1].sum(axis=(1, 2)).cumsum()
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
        and sum(math.prod(v['shape']) for v in params.values()) == RECIPE['parameters'],
        'Unexpected weights',
    )
    history = [json.loads(line) for line in log.read_bytes().splitlines()]
    need(
        len(history) == timings['fallback']['observed_training_steps'] == RECIPE['updates']
        and history[-1] == meta['last'],
        'Incomplete training',
    )
    elapsed = 0
    for i, r in enumerate(history, 1):
        need(
            r['step'] == i
            and r['lr'] == rate(i)
            and r['tokens'] == tokens[i - 1]
            and r['targets'] == targets[i - 1]
            and r['elapsed'] > elapsed
            and all(math.isfinite(r[k]) for k in ('loss', 'norm', 'elapsed')),
            'Bad update',
        )
        elapsed = r['elapsed']
    dev = development()
    scorer = legacy_scorer()
    selected = select(load_tokenizer(joint.training.parent()))
    need(read(run / 'prompts.json') == list(selected.values()), 'Unknown prompts')
    base = [json.loads(line)['routed'] for line in (EVAL / 'breadth.jsonl').read_bytes().splitlines()]
    candidate = base.copy()
    for i, (index, line) in enumerate(
        zip(selected, (run / 'answers.jsonl').read_bytes().splitlines(), strict=True)
    ):
        r = json.loads(line)
        need(
            r['index'] == i
            and 0 <= r['generated_tokens'] <= r['token_budget'] == 256
            and 0 <= r['first_token_seconds'] <= r['seconds'] < RECIPE['task_seconds']
            and r['stop_reason'] == ('token_limit' if r['generated_tokens'] == 256 else 'special_token'),
            'Invalid generation',
        )
        candidate[index] = r
    metrics = {}
    hits = {}
    for name, rows in [('joint', base), ('adapter', candidate)]:
        summary, values = breadth(dev, rows, scorer)
        by_source = defaultdict(Counter)
        for i in selected:
            by_source[dev[i][0]['source']].update(
                tasks=1,
                correct=values[i],
                cutoffs=int(rows[i]['stop_reason'] == 'token_limit'),
                tokens=rows[i]['generated_tokens'],
            )
        hits[name] = [values[i] for i in selected]
        metrics[name] = dict(
            correct=summary['correct'], fallback_correct=sum(hits[name]), by_source=by_source
        )
    need(metrics['joint']['correct'] == 434, 'Changed baseline')
    return dict(
        coverage=plan['coverage'],
        training=meta,
        metrics=metrics,
        paired=pairs(hits['joint'], hits['adapter']),
        adapter_bytes=path.stat().st_size,
    )
