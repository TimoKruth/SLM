"""Replication on different training questions, with paired cache controls."""

import json
import math
from collections import Counter

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import normalized
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import check_weights, pairs, read

from . import cache_data as data
from . import study_recall as prior
from .joint_inference import method
from .recall_data import training_table
from .study_ablation import tensor_index
from .study_compact import outputs
from .study_joint import parent
from .study_merge import read_tensor

ARMS = ['fixed1', 'varied1', 'direct1', 'direct2', 'varied2', 'fixed2']
RECIPE = dict(prior.RECIPE, phases=['cache'], arms=ARMS, seeds=data.SEEDS_NEW)
MEASURES = ['original', 'instruction', 'rewrite', 'joint', 'omitted']


def worker(phase):
    return 'fastcycle.cache_worker'


def inputs(run):
    return prior.inputs(run) + [
        prior.first.REPORTS / 'CACHE_PROTOCOL.md',
        *(
            ROOT / 'fastcycle' / f'{name}.py'
            for name in ('study_recall', 'study_merge', 'choice_order', 'cache_data', 'cache_worker')
        ),
    ]


def spec(name):
    need(name in ARMS, 'Wrong cache arm')
    return name[:-1], data.SEEDS_NEW[int(name[-1]) - 1]


def prepare(run):
    prior.first.prepare(run)
    tok = load_tokenizer(parent())
    qs, ys, counts = data.cohort(tok)
    need(len(qs) == len(ys) == 1056 and all(method(tok, q) == 'causal' for q in qs), 'Wrong probe route')
    packed = data.pack(training_table(tok, qs, ys))
    for arm in ARMS:
        freq = Counter()
        for x, y, indices, frame in data.batches(packed, *spec(arm)):
            need(
                x.shape == y.shape == (8, 128) and len(set(indices)) == 8 and y.sum() > 0,
                'Invalid training batch',
            )
            freq.update((i, frame) for i in indices)
        frames = 1 if arm.startswith('fixed') else 4
        need(freq == {(i, f): 32 // frames for i in range(240) for f in range(frames)}, 'Mismatched exposure')
    return dict(training=240, omitted=96, recall=len(qs), rules=counts, draws=7680)


def tensors(path):
    check_weights(path)
    with path.open('rb') as f:
        offset, index = tensor_index(f)
        need(len(index) == 36 and all(k.endswith(('.left', '.right')) for k in index), 'Bad adapter')
        result = {k: read_tensor(f, offset, t) for k, t in index.items()}
    need(sum(t.size for t in result.values()) == RECIPE['parameters'], 'Wrong rank')
    return result


def trace(folder, item, packed):
    path = folder / 'adapter.safetensors'
    log = folder / 'steps.jsonl'
    need(sha(path) == item['weights'] and sha(log) == item['steps'], 'Changed endpoint')
    params = tensors(path)
    kind, seed = spec(folder.name)
    frames = {'direct': 0, 'varied': 4, 'fixed': 1}[kind]
    elapsed = item['build_seconds']
    need(
        item['cache_bytes'] == frames * 240 * 127 * 768 * 4
        and item['peak_mib'] > 0
        and (elapsed > 0 if frames else elapsed == 0),
        'Invalid cache',
    )
    tokens = targets = 0
    values = []
    for i, (line, (x, y, indices, frame)) in enumerate(
        zip(log.read_bytes().splitlines(), data.batches(packed, kind, seed), strict=True), 1
    ):
        row = json.loads(line)
        tokens += int(np.count_nonzero(x[:, 1:]))
        targets += int(y.sum())
        need(
            row['step'] == i
            and row['frame'] == frame
            and row['indices'] == indices
            and row['tokens'] == tokens
            and row['targets'] == targets
            and row['lr'] == prior.rate(i)
            and math.isfinite(row['loss'])
            and 0 <= row['norm'] < math.inf
            and elapsed < row['seconds'] <= item['train_seconds'],
            'Trace mismatch',
        )
        elapsed = row['seconds']
        values.append([row['loss'], row['norm']])
    need(len(values) == 960, 'Incomplete fit')
    stats = dict(tokens=tokens, targets=targets, mean_loss=round(float(np.mean(np.array(values)[:, 0])), 6))
    return params, np.array(values), stats


def differences(cached, direct):
    params, values, _ = cached
    ref, expected, _ = direct
    need(params.keys() == ref.keys() and all(params[k].shape == ref[k].shape for k in ref), 'Tensor mismatch')
    drift = np.abs(values - expected)
    return dict(
        max_loss=float(drift[:, 0].max()),
        max_norm=float(drift[:, 1].max()),
        unequal_losses=int(np.count_nonzero(drift[:, 0])),
        unequal_norms=int(np.count_nonzero(drift[:, 1])),
        unequal_tensors=sum(params[k].tobytes() != ref[k].tobytes() for k in ref),
        max_weight=max(float(np.abs(params[k] - ref[k]).max()) for k in ref),
    )


def measure(rows, answers):
    need(
        len(rows) == len(answers) == 1056
        and all(
            r['method'] == 'causal'
            and r['generated_tokens'] <= 16
            and (r['generated_tokens'] == 16) == (r['stop_reason'] == 'token_limit')
            for r in rows
        ),
        'Invalid probe',
    )
    hits = [
        int(r['stop_reason'] == 'complete' and normalized(r['generated']) == normalized(a))
        for r, a in zip(rows, answers, strict=True)
    ]
    by = {k: hits[i * 240 : (i + 1) * 240] for i, k in enumerate(MEASURES)}
    score = {k: sum(v) for k, v in by.items()}
    score.update(
        all_four=sum(map(all, zip(*(by[k] for k in MEASURES[:4]), strict=True))),
        cutoffs=sum(r['stop_reason'] == 'token_limit' for r in rows),
    )
    return by, score


def report(run, plan, timings):
    results = read(run / 'results.json')
    need(
        read(run / 'status.json')['deadline'] <= RECIPE['end']
        and set(results) == {'start', *ARMS}
        and timings['cache']['observed_training_steps'] == 5760,
        'Incomplete cache campaign',
    )
    tok = load_tokenizer(parent())
    qs, answers, rules = data.cohort(tok)
    need(rules == plan['coverage']['rules'], 'Changed questions')
    packed = data.pack(training_table(tok, qs, answers))
    traces, metrics, hits, journals = {}, {}, {}, {}
    for k, item in results.items():
        rows, elapsed = outputs(run / k / 'recall.jsonl', 1056, item['probe'])
        journals[k] = rows
        hits[k], metrics[k] = measure(rows, answers)
        metrics[k]['probe_seconds'] = round(elapsed, 4)
        if k != 'start':
            traces[k] = trace(run / k, item, packed)
            metrics[k]['training'] = traces[k][2]
    paired = {}
    performance = {}
    for i in ('1', '2'):
        cached, direct = 'varied' + i, 'direct' + i
        for a, b in [('fixed' + i, cached), (cached, direct), ('start', cached)]:
            paired[b + '_vs_' + a] = {k: pairs(hits[a][k], hits[b][k]) for k in MEASURES}
        performance[i] = dict(
            **differences(traces[cached], traces[direct]),
            unequal_outputs=sum(x != y for x, y in zip(journals[cached], journals[direct], strict=True)),
            speedup=results[direct]['train_seconds'] / results[cached]['train_seconds'],
        )
    return dict(
        coverage=plan['coverage'], training=results, metrics=metrics, paired=paired, performance=performance
    )
