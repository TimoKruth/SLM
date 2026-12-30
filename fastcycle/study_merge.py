"""One fixed development screen of averaged FP32 networks and balanced option order."""

import math
from collections import Counter, defaultdict
from contextlib import ExitStack

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import legacy_scorer
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import check_weights, read

from . import choice_order as choice
from . import study_learning as first
from .study_ablation import FROZEN, tensor_index
from .study_blind import delta
from .study_compact import outputs
from .study_depth import baseline
from .study_exam import development
from .study_grounding_eval import breadth
from .study_joint import parent
from .study_long import routes

LEARNING = ROOT / 'runs/learning-2026-12-30'
PUBLISHED = first.REPORTS / 'aggregate.json'
NETWORKS = {'shared': [], 'raw': ['raw1', 'raw2'], 'all': first.ARMS}
RECIPE = dict(
    seconds=900,
    phases=['merge'],
    networks=NETWORKS,
    policies=list(choice.POLICIES),
    end=first.END,
    base=first.gap.BASE,
    source='ad9fb16a54f77402b2bf5b2ead1f6dff9c7be9b34dcf5872fbd6a3abf4c8f02b',
)


def worker(phase):
    return 'fastcycle.merge_worker'


def member(name):
    return LEARNING / name / 'model.safetensors'


def inputs(run):
    return (
        first.inputs(run)
        + [ROOT / 'fastcycle' / f'{n}.py' for n in ('study_learning', 'choice_order', 'merge_worker')]
        + [
            first.REPORTS / 'SELECTION.md',
            PUBLISHED,
            LEARNING / 'plan.json',
            LEARNING / 'status.json',
            LEARNING / 'results.json',
            *(member(k) for k in first.ARMS),
        ]
    )


def prepare(run):
    first.gap.baseline()
    evidence = read(PUBLISHED)
    need(
        read(LEARNING / 'status.json')['status'] == 'completed'
        and not (LEARNING / 'STOP').exists()
        and evidence['plan_sha256'] == sha(LEARNING / 'plan.json') == RECIPE['source']
        and evidence['training'] == read(LEARNING / 'results.json')['fits'],
        'Invalid training provenance',
    )
    for k in first.ARMS:
        need(sha(member(k)) == evidence['training'][k]['weights'], 'Changed endpoint')
    ids, _, questions, other = partition()
    need(len(ids) == 723 and len(other) == 298, 'Unexpected routes')
    tok = load_tokenizer(parent())
    totals = Counter()
    for q in questions:
        p = choice.parse_options(q)
        need(
            len(choice.views(tok, p, 'calibrated')) == choice.counts(p)['calibrated'], 'Invalid option order'
        )
        totals.update(choice.counts(p))
    return dict(choices=len(ids), other=len(other), evaluations=totals, source_report=sha(PUBLISHED))


def partition():
    dev = development()
    rows = baseline()
    ids = [i for i, r in enumerate(rows) if r['method'] == 'option']
    rest = [i for i, r in enumerate(rows) if r['method'] != 'option']
    return ids, rest, [dev[i][0]['prompt'] for i in ids], [dev[i][0]['prompt'] for i in rest]


def read_tensor(stream, base, t):
    start, end = t['data_offsets']
    need(t['dtype'] == 'F32' and end - start == 4 * math.prod(t['shape']), 'Invalid FP32 tensor')
    stream.seek(base + start)
    return np.frombuffer(stream.read(end - start), dtype='<f4').reshape(t['shape'])


def mean_tensors(paths, shared_path):
    need(len(paths) >= 2, 'Missing merge members')
    with ExitStack() as stack:
        streams = [stack.enter_context(path.open('rb')) for path in [shared_path, *paths]]
        indices = [tensor_index(f) for f in streams]
        names = indices[0][1].keys()
        need(all(idx.keys() == names for _, idx in indices), 'Tensor inventory drift')
        for k in sorted(names):
            shared = read_tensor(streams[0], indices[0][0], indices[0][1][k])
            if k.startswith(FROZEN):
                yield k, shared
                continue
            value = np.zeros_like(shared)
            for fp, (offset, idx) in zip(streams[1:], indices[1:], strict=True):
                x = read_tensor(fp, offset, idx[k])
                need(x.shape == shared.shape, 'Inconsistent tensor shapes')
                value += x
            value /= len(paths)
            need(np.isfinite(value).all(), 'Invalid parameter average')
            yield k, value


def verify_network(run, name, info):
    members = NETWORKS[name]
    if not members:
        need(info['weights'] == first.gap.BASE, 'Changed shared start')
        return
    path = run / name / 'model.safetensors'
    need(sha(path) == info['weights'], 'Changed merged weights')
    check_weights(path)
    with path.open('rb') as f:
        offset, idx = tensor_index(f)
        for k, value in mean_tensors([member(m) for m in members], first.gap.WEIGHTS):
            actual = read_tensor(f, offset, idx.pop(k))
            need(actual.tobytes() == value.tobytes(), 'Parameter mean drift')
        need(not idx, 'Extra parameter')


def choose(metrics):
    eligible = [
        k
        for k, v in metrics.items()
        if k != 'shared-dual'
        and v['by_route']['option']['correct'] >= 363
        and v['by_route']['span']['correct'] >= 50
        and v['by_route']['causal']['limited'] <= 33
    ]

    def key(k):
        network, mode = k.split('-')
        return (
            -metrics[k]['correct'],
            metrics[k]['evaluations'],
            list(NETWORKS).index(network),
            choice.POLICIES.index(mode),
        )

    return dict(qualified=bool(eligible), policy=min(eligible, key=key) if eligible else 'raw-dual')


def summarize(dev, rows, scorer):
    score, hits = breadth(dev, rows, scorer)
    sources = defaultdict(Counter)
    for (task, _), hit in zip(dev, hits, strict=True):
        sources[task['source']].update(tasks=1, correct=hit)
    return dict(**score, by_route=routes(rows, hits), by_source=sources), hits


def report(run, plan, timings):
    models = read(run / 'results.json')
    need(
        set(models) == set(NETWORKS) and read(run / 'status.json')['deadline'] <= first.END,
        'Incomplete screen',
    )
    dev = development()
    tok = load_tokenizer(parent())
    ids, rest, prompts, other = partition()
    scorer = legacy_scorer()
    control = baseline()
    metrics = {}
    hits = {}
    sources = [t['source'] for t, _ in dev]
    for name in NETWORKS:
        item = models[name]
        verify_network(run, name, item)
        folder = run / name
        path = folder / 'scores.npy'
        need(sha(path) == item['scores'] and item['choice_seconds'] > 0, 'Missing scores')
        values = choice.analyze(prompts, np.load(path, allow_pickle=False))
        answers, _ = outputs(folder / 'other.jsonl', len(other), item['other'])
        for mode, (texts, n) in values.items():
            rows = [None] * len(dev)
            for i, r in zip(rest, answers, strict=True):
                rows[i] = r
            for i, text in zip(ids, texts, strict=True):
                rows[i] = dict(
                    method='option',
                    generated=text,
                    generated_tokens=len(tok.encode(text).ids),
                    stop_reason='complete',
                )
            need(
                all(a['method'] == b['method'] for a, b in zip(control, rows, strict=True))
                and n == plan['coverage']['evaluations'][mode],
                'Routing drift',
            )
            key = name + '-' + mode
            score, hits[key] = summarize(dev, rows, scorer)
            if key == 'shared-dual':
                need(
                    all(rows[i]['generated'] == control[i]['generated'] for i in ids)
                    and hits[key] == breadth(dev, control, scorer)[1],
                    'Shared baseline mismatch',
                )
            metrics[key] = dict(**score, evaluations=n)
    paired = {k: delta(sources, hits['shared-dual'], v) for k, v in hits.items() if k != 'shared-dual'}
    return dict(
        coverage=plan['coverage'], models=models, metrics=metrics, paired=paired, selection=choose(metrics)
    )
