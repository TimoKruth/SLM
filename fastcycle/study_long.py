"""Fixed training study with a matched control and one independent source."""

import json
import math
from collections import Counter, defaultdict

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import legacy_scorer
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import check_weights, read

from . import gap, long_data, long_panel
from .study_blind import delta
from .study_compact import outputs
from .study_depth import baseline, parameters, parent
from .study_exam import development
from .study_grounding_eval import breadth

REPORTS = ROOT / 'reports/long197-2026-12-30'
TRAIN = long_panel.SOURCE.parent / 'train'
EXTERNAL = long_panel.SOURCE.parent / 'external'
TRAIN_HASH = '252197787b06f50f732d8460c5f8ed1d9e84a26f2f6dc90625433207044ef44a'
SEAL_HASH = '46587b3120c32e03e788c3ae1be25b29aa4ddaf86e4edc0d90afd711e4653454'
ARMS = {
    'large1': [30124001, 26],
    'small1': [30124001, 12],
    'small2': [30124002, 12],
    'large2': [30124002, 26],
}
RECIPE = dict(
    seconds=5400,
    phases=['long197'],
    arms=ARMS,
    order=list(ARMS),
    updates=1800,
    lr=8e-6,
    base=gap.BASE,
    training=TRAIN_HASH,
    seal=SEAL_HASH,
)


def worker(phase):
    return 'fastcycle.long_worker'


def rate(i):
    fraction = max(0, (i - 100) / (RECIPE['updates'] - 100))
    return RECIPE['lr'] * min(1, i / 100) * (0.55 + 0.45 * math.cos(math.pi * fraction))


def inputs(run):
    return gap.common(
        [
            'long_data',
            'long_panel',
            'long_worker',
            'adapter_panel',
            'replication_panel',
            'study_fallback',
            'study_blind',
            'study_compact',
            'study_composition',
            'depth_worker',
            'study_depth',
            'worked',
            'study_consistency',
            'recovery',
        ]
    ) + [
        REPORTS / 'PROTOCOL.md',
        TRAIN / 'manifest.json',
        TRAIN / '30124001.npz',
        TRAIN / '30124002.npz',
        EXTERNAL / 'seal.json',
        EXTERNAL / 'requests.json',
        long_panel.SOURCE,
        run / 'development.json',
    ]


def prepare(run):
    gap.baseline()
    need(
        sha(TRAIN / 'manifest.json') == TRAIN_HASH and sha(EXTERNAL / 'seal.json') == SEAL_HASH,
        'Changed draws',
    )
    train = read(TRAIN / 'manifest.json')
    panel = read(EXTERNAL / 'seal.json')
    need(
        train['sampler'] == sha(long_data.__file__)
        and panel['sampler'] == sha(long_panel.__file__)
        and panel['requests'] == sha(EXTERNAL / 'requests.json')
        and panel['key'] == sha(EXTERNAL / 'selection.json')
        and sha(long_panel.SOURCE) == long_panel.DIGEST,
        'Preparation drift',
    )
    for seed in set(s for s, _ in ARMS.values()):
        need(sha(TRAIN / f'{seed}.npz') == train['batches'][str(seed)], 'Batch drift')
        counts = Counter()
        for task, x, y, n, t in long_data.batches(TRAIN, seed, RECIPE['updates']):
            counts[task] += 1
            need(0 < n <= 1024 and t > 0 and len(x) == len(y), 'Invalid training batch')
            if task == 'option':
                ends = y[:, 1:]
                need(
                    np.all((ends >= 0).sum(axis=1) >= 2)
                    and np.all(ends < x.shape[1])
                    and np.all(y[:, 0] >= 0)
                    and np.all(ends[np.arange(len(y)), y[:, 0]] >= 0),
                    'Invalid options',
                )
            elif task == 'span':
                need(np.all(y[:, 1] >= y[:, 0]) and np.all(y < x.shape[1]), 'Invalid passage')
            else:
                need(np.all(y.sum(axis=1) > 0) and np.all((y == 0) | (y == 1)), 'Invalid mask')
        need(counts == dict(option=1260, span=270, language=270), 'Schedule drift')
    prompts = [t['prompt'] for t, _ in development()]
    rows = baseline()
    probe = [
        i
        for route in ('option', 'span')
        for i in [i for i, r in enumerate(rows) if r['method'] == route][:64]
    ]
    need(len(prompts) == 1021 and len(probe) == 128, 'Development drift')
    write(run / 'development.json', dict(questions=prompts, probe=probe))
    return dict(
        training=train['coverage'], external=panel['coverage'], development=len(prompts), probe=len(probe)
    )


def audit_fit(run, name, result):
    seed, layers = ARMS[name]
    folder = run / name
    log = folder / 'steps.jsonl'
    path = folder / 'model.safetensors'
    need(sha(log) == result['steps'] and sha(path) == result['weights'], 'Training drift')
    check_weights(path)
    with path.open('rb') as stream:
        tensors = json.loads(stream.read(int.from_bytes(stream.read(8), 'little')))
    count = sum(math.prod(t['shape']) for k, t in tensors.items() if k != '__metadata__')
    need(count == parameters(layers) == result['parameters'], 'Size mismatch')
    records = [json.loads(line) for line in log.read_bytes().splitlines()]
    tokens = targets = 0
    seconds = 0
    stats = defaultdict(Counter)
    stream = long_data.batches(TRAIN, seed, RECIPE['updates'])
    for i, (r, (task, ids, _, n, t)) in enumerate(zip(records, stream, strict=True), 1):
        tokens += n
        targets += t
        need(
            r['step'] == i
            and r['task'] == task
            and r['tokens'] == tokens
            and r['targets'] == targets
            and r['lr'] == rate(i)
            and seconds < r['seconds'] <= result['train_seconds']
            and np.isfinite(r['loss'])
            and np.isfinite(r['norm']),
            'Incomplete training',
        )
        seconds = r['seconds']
        stats[task].update(steps=1, examples=len(ids), tokens=n, targets=t)
    need(seconds == result['train_seconds'] and len(records) == RECIPE['updates'], 'Incomplete training time')
    return dict(
        by_objective=stats, tokens=tokens, targets=targets, positions_per_second=round(tokens / seconds, 2)
    )


def routes(rows, hits):
    info = defaultdict(Counter)
    for r, h in zip(rows, hits, strict=True):
        info[r['method']].update(
            tasks=1,
            correct=h,
            empty=int(not r['generated'].strip()),
            limited=int(r['stop_reason'] == 'token_limit'),
        )
    return info


def development_report(run, results):
    dev = development()
    prompts = read(run / 'development.json')
    need(prompts['questions'] == [t['prompt'] for t, _ in dev], 'Question drift')
    probe = prompts['probe']
    scorer = legacy_scorer()
    rows = baseline()
    score, control = breadth(dev, rows, scorer)
    need(score['correct'] == 434, 'Changed control')
    stats = {'start': dict(**score, by_route=routes(rows, control), probe=sum(control[j] for j in probe))}
    hits = {'start': control}
    for name in ARMS:
        item = results[name]
        training = audit_fit(run, name, item)
        probes = {}
        for i in ('600', '1200'):
            records, _ = outputs(run / name / (i + '.jsonl'), len(probe), item[i])
            probes[i] = breadth([dev[j] for j in probe], records, scorer)[0]['correct']
        out, elapsed = outputs(run / name / '1800.jsonl', len(dev), item['1800'])
        need(all(a['method'] == b['method'] for a, b in zip(out, rows, strict=True)), 'Routing drift')
        score, hits[name] = breadth(dev, out, scorer)
        probes['1800'] = sum(hits[name][j] for j in probe)
        stats[name] = dict(
            **score,
            by_route=routes(out, hits[name]),
            probes=probes,
            training=training,
            inference_seconds=round(elapsed, 4),
            items_per_second=round(len(dev) / elapsed, 3),
        )
    return dict(metrics=stats, paired=contrasts([t['source'] for t, _ in dev], hits))


def contrasts(strata, hits):
    pairs = [('start', k) for k in ARMS] + [('small1', 'large1'), ('small2', 'large2')]
    return {b + '_vs_' + a: delta(strata, hits[a], hits[b]) for a, b in pairs}


def validate_passes(run, results, count):
    meta = read(run / 'external.json')
    lock = read(run / 'endpoints.json')
    need(
        sha(run / 'endpoints.json') == meta['lock']
        and lock['training'] == sha(run / 'training.json')
        and lock['plan'] == sha(run / 'plan.json')
        and lock['base'] == gap.BASE
        and lock['weights'] == {k: results[k]['weights'] for k in ARMS}
        and set(meta['arms']) == {'start', *ARMS},
        'Endpoint lock drift',
    )
    predictions = {}
    previous = lock['locked']
    need(read(run / 'authorization.json')['start'] <= previous, 'Bad lock time')
    for name in ('start', *ARMS):
        item = meta['arms'][name]
        path = run / f'{name}.npy'
        need(
            item['weights'] == (gap.BASE if name == 'start' else lock['weights'][name])
            and previous <= item['started'] < read(run / 'status.json')['heartbeat']
            and item['seconds'] > 0
            and sha(path) == item['scores'],
            'Invalid pass',
        )
        previous = item['started']
        scores = np.load(path, allow_pickle=False)
        need(scores.shape == (count, 2, 4) and np.isfinite(scores).all(), 'Incomplete choice journal')
        predictions[name] = scores.mean(axis=1).argmax(axis=1).tolist()
    return meta, predictions


def unlock(coverage):
    import pyarrow.parquet as pq

    key = EXTERNAL / 'selection.json'
    need(sha(key) == read(EXTERNAL / 'seal.json')['key'], 'Draw changed')
    held = read(key)
    selected, draw = long_panel.draw(load_tokenizer(parent()), held['seed'])
    indices, subjects, prompts = zip(*selected, strict=True)
    need(
        coverage == draw
        and list(indices) == held['indices']
        and list(prompts) == read(EXTERNAL / 'requests.json'),
        'Failed draw reconstruction',
    )
    answers = pq.read_table(long_panel.SOURCE, columns=['answer']).column('answer')
    targets = [answers[i].as_py() for i in indices]
    need(all(type(y) is int and 0 <= y < 4 for y in targets), 'Invalid external label')
    return subjects, targets


def advantage(dev, external):
    return all(
        external['paired'][f'large{i}_vs_small{i}']['interval_pp'][0] > 0
        and all(
            dev['metrics'][f'large{i}']['by_route'][route]['correct']
            >= dev['metrics']['start']['by_route'][route]['correct']
            for route in ('option', 'span')
        )
        for i in (1, 2)
    )


def report(run, plan, timings):
    results = read(run / 'training.json')
    coverage = plan['coverage']
    need(
        set(results) == set(ARMS) and timings['long197']['observed_training_steps'] == 7200,
        'Missing training',
    )
    meta, predictions = validate_passes(run, results, coverage['external']['items'])
    dev = development_report(run, results)
    subjects, targets = unlock(coverage['external'])
    hits = {}
    stats = {}
    for name, answers in predictions.items():
        hits[name] = [int(y == a) for y, a in zip(targets, answers, strict=True)]
        groups = defaultdict(Counter)
        for subject, hit in zip(subjects, hits[name], strict=True):
            groups[subject].update(tasks=1, correct=hit)
        stats[name] = dict(tasks=len(answers), correct=sum(hits[name]), by_subject=groups)
    external = dict(metrics=stats, paired=contrasts(subjects, hits), journals=meta)
    return dict(
        coverage=coverage,
        training=results,
        development=dev,
        external=external,
        size_advantage=advantage(dev, external),
    )
