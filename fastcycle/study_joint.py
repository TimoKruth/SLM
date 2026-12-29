"""Train one shared model on three objectives, preserving the original generation path."""

import json
import math
from collections import Counter, defaultdict

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from screening.prepare import CHECKPOINT_SHA256, DATA, Sampler, need
from slm.artifacts import validate_weights
from slm.breadth import BENCHMARK47_FAMILIES, sampling_weights
from tools.screen_report import check_weights, read

from . import study_options, study_reader
from .run import verify
from .study_transfer import parent

SPAN = ROOT / 'runs/reader-2026-12-30'
OPTION = ROOT / 'runs/options-guarded-2026-12-30'
RECIPE = dict(
    seconds=10800,
    phases=['joint'],
    seed=30122028,
    depth=4,
    updates=dict(span=9000, option=12000, language=6000),
    lr=2e-5,
    warmup=500,
    snapshot=1000,
    parent=CHECKPOINT_SHA256,
    span_plan='7fadae28a78b6b13c7d3fcc7c78c91e4d56a3a1b66a2bde2db96a66fc63edc73',
    option_plan='a1e61e1edbaeb2f5769352cc383f7ddc996103ee9c2507d328404ba0ca6ea65d',
)
PARAMETERS = 97536768 + 3 * 768


def worker(phase):
    return 'fastcycle.joint_worker'


def inputs(run):
    result = [
        ROOT / 'fastcycle' / (name + '.py')
        for name in (
            'joint_worker',
            'joint_model',
            'study_reader',
            'study_options',
            'align_worker',
            'transfer_worker',
        )
    ]
    return (
        result
        + study_options.inputs(OPTION)
        + study_reader.inputs(SPAN)
        + [
            ROOT / 'reports/overnight-2026-12-30/JOINT.md',
            SPAN / 'plan.json',
            OPTION / 'plan.json',
            run / 'replay.npy',
            run / 'schedule.npy',
        ]
    )


def schedule(counts, seed):
    # Distribute every task throughout the decay, including the final block.
    need(all(n > 0 and n % 1000 == 0 for n in counts.values()), 'Invalid update allocation')
    block = np.repeat(np.arange(len(counts)), [n // 1000 for n in counts.values()])
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(block) for _ in range(1000)]).astype(np.int32)


def replay(run):
    s = Sampler(DATA, 'train', RECIPE['seed'], context=256)
    mass = sampling_weights(s.names, families=BENCHMARK47_FAMILIES)
    need(len(s.names) == 47 and np.allclose(s.probs, [mass[k] for k in s.names]), 'Replay distribution drift')
    count = RECIPE['updates']['language'] * 8
    data = np.zeros((2, count, 256), dtype=np.uint16)
    counts = Counter()
    unique = set()
    for i, src in enumerate(s.rng.choice(s.names, count, p=s.probs).tolist()):
        off, n = map(int, s.indices[src][s.rng.integers(len(s.indices[src]))])
        ids = s.tokens[src][off : off + n]
        start = int(np.argmax(s.answers[src][off : off + n])) + 1
        need(
            ids[0] == 1 and start >= 2 and ids[start - 2] == 4 and start < n - 2 and ids[-2] == 2,
            'Malformed example',
        )
        data[0, i, :n] = ids
        data[1, i, start : n - 1] = 1
        counts[src] += 1
        unique.add((src, off))
    need(len(counts) == 47, 'Missing replay sources')
    np.save(run / 'replay.npy', data.reshape(2, -1, 8, 256), allow_pickle=False)
    return dict(
        records=count,
        unique=len(unique),
        sources=counts,
        targets=int(data[1].sum()),
        positions=int(np.count_nonzero(data[0, :, 1:])),
    )


def prepare(run):
    need(sha(parent().weights) == RECIPE['parent'] and validate_weights(parent()) == 97536768, 'Parent drift')
    span = verify(study_reader, SPAN, RECIPE['span_plan'], False)
    option = verify(study_options, OPTION, RECIPE['option_plan'], False)
    for task, plan in [('span', span), ('option', option)]:
        need(plan['recipe']['updates'] == RECIPE['updates'][task], 'Schedule coverage mismatch')
    np.save(run / 'schedule.npy', schedule(RECIPE['updates'], RECIPE['seed']), allow_pickle=False)
    return dict(span=span['coverage'], option=option['coverage'], language=replay(run))


def batches(run):
    with np.load(SPAN / 'batches.npz', allow_pickle=False) as d:
        spans = (d['ids'], d['labels'], d['widths'])
    with np.load(OPTION / 'batches.npz', allow_pickle=False) as d:
        choices = (d['ids'][1], d['labels'][1], d['widths'])
    replay_ids, mask = np.load(run / 'replay.npy', allow_pickle=False)
    order = np.load(run / 'schedule.npy', allow_pickle=False)
    need(np.array_equal(order, schedule(RECIPE['updates'], RECIPE['seed'])), 'Invalid schedule')
    streams = {
        'span': zip(*spans, strict=True),
        'option': zip(*choices, strict=True),
        'language': zip(replay_ids, mask, strict=True),
    }
    tasks = list(RECIPE['updates'])
    for index in order:
        task = tasks[int(index)]
        if task == 'language':
            ids, labels = next(streams[task])
            tokens = int(np.count_nonzero(ids[:, 1:]))
            targets = int(labels.sum())
        else:
            seq, labels, width = next(streams[task])
            ids = seq.reshape(-1, int(width))
            labels = labels[: len(ids)]
            tokens = int(np.count_nonzero(ids))
            targets = len(ids) * (2 if task == 'span' else 1)
        yield task, ids, labels, tokens, targets
    need(all(next(stream, None) is None for stream in streams.values()), 'Unused batches')


def rate(step):
    fraction = max(0, (step - RECIPE['warmup']) / (sum(RECIPE['updates'].values()) - RECIPE['warmup']))
    return RECIPE['lr'] * min(1.0, step / RECIPE['warmup']) * (0.55 + 0.45 * math.cos(math.pi * fraction))


def report(run, plan, timings):
    folder = run / 'model'
    final = read(folder / 'trained.json')
    weights = folder / 'joint.safetensors'
    log = folder / 'steps.jsonl'
    need(sha(weights) == final['weights'] and sha(log) == final['journal'], 'Endpoint drift')
    check_weights(weights)
    with weights.open('rb') as stream:
        meta = json.loads(stream.read(int.from_bytes(stream.read(8), 'little')))
    need(
        meta['span.weight']['shape'] == [2, 768]
        and meta['option.weight']['shape'] == [1, 768]
        and sum(math.prod(v['shape']) for k, v in meta.items() if k != '__metadata__') == PARAMETERS,
        'Invalid model layout',
    )
    rows = [json.loads(line) for line in log.read_bytes().splitlines()]
    need(
        len(rows) == sum(RECIPE['updates'].values()) == timings['joint']['observed_training_steps']
        and final['last'] == rows[-1],
        'Incomplete training',
    )
    totals = defaultdict(Counter)
    losses = defaultdict(list)
    elapsed = tokens = targets = 0
    for i, (row, (task, _, _, n, t)) in enumerate(zip(rows, batches(run), strict=True), 1):
        tokens += n
        targets += t
        need(
            row['step'] == i
            and row['objective'] == task
            and row['lr'] == rate(i)
            and row['tokens'] == tokens
            and row['targets'] == targets
            and row['elapsed'] > elapsed
            and all(math.isfinite(row[k]) for k in ('loss', 'elapsed', 'norm')),
            'Bad update',
        )
        totals[task].update(steps=1, positions=n, targets=t)
        losses[task].append(row['loss'])
        elapsed = row['elapsed']
    for task, v in totals.items():
        need(
            v['steps'] == RECIPE['updates'][task] and v['positions'] == plan['coverage'][task]['positions'],
            'Coverage mismatch',
        )
    return dict(
        coverage=plan['coverage'],
        training=final,
        totals=totals,
        parameters=PARAMETERS,
        positions_per_second=round(tokens / elapsed, 2),
        loss_by_1000={
            k: [round(sum(v[i : i + 1000]) / 1000, 4) for i in range(0, len(v), 1000)]
            for k, v in losses.items()
        },
    )
