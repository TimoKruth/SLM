"""One-factor comparisons on locked development schedules, without external inference."""

import json
import math
from collections import Counter, defaultdict

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import legacy_scorer
from screening.prepare import need
from tools.screen_report import check_weights, read

from . import gap, long_data
from . import study_long as previous
from .study_blind import delta
from .study_compact import outputs
from .study_depth import baseline
from .study_exam import development
from .study_grounding_eval import breadth
from .study_joint import PARAMETERS

REPORTS = ROOT / 'reports/ablation-2026-12-30'
PRIOR = ROOT / 'runs/long197-2026-12-30'
EVIDENCE = previous.REPORTS / 'aggregate.json'
PROMPTS = PRIOR / 'development.json'
TRAIN = previous.TRAIN
SEEDS = [30124001, 30124002]
COMPARISONS = {'ce': 'margin', 'slow': 'ce', 'frozen': 'ce'}
ARMS = ['ce1', 'slow1', 'frozen1', 'frozen2', 'slow2', 'ce2']
RECIPE = dict(
    seconds=2700,
    phases=['ablation'],
    arms=ARMS,
    comparisons=COMPARISONS,
    seeds=SEEDS,
    updates=1800,
    lr=8e-6,
    slow_scale=0.25,
    frozen_blocks=8,
    base=gap.BASE,
    training=previous.TRAIN_HASH,
    controls='6c2c8d2b4a98f2a90f3286ce3b684e8b10e499103fe582af6b6fd6d92da26966',
)
FROZEN = ('backbone.embedding.', *(f'backbone.blocks.{i}.' for i in range(RECIPE['frozen_blocks'])))


def worker(phase):
    return 'fastcycle.ablation_worker'


def inputs(run):
    return gap.common(
        [
            'ablation_worker',
            'study_long',
            'long_worker',
            'long_data',
            'long_panel',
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
        EVIDENCE,
        PROMPTS,
        TRAIN / 'manifest.json',
        *(TRAIN / f'{seed}.npz' for seed in SEEDS),
        *(PRIOR / f'small{i}/1800.jsonl' for i in (1, 2)),
    ]


def seed_for(name):
    need(name in ARMS, 'Unknown fit')
    return SEEDS[int(name[-1]) - 1]


def rate(name, step):
    need(name in ARMS and 1 <= step <= RECIPE['updates'], 'Invalid schedule')
    return previous.rate(step) * (RECIPE['slow_scale'] if name.startswith('slow') else 1)


def trainable(name):
    return 28320768 if name.startswith('frozen') else PARAMETERS


def prepare(run):
    gap.baseline()
    need(
        sha(EVIDENCE) == RECIPE['controls']
        and sha(TRAIN / 'manifest.json') == previous.TRAIN_HASH
        and sha(PROMPTS) == '0abe644021d8fe5a91998d26eaadbeab9a8ce62a7cd820a0914fca7d33b65131',
        'Control drift',
    )
    manifest = read(TRAIN / 'manifest.json')
    need(sha(long_data.__file__) == manifest['sampler'], 'Sampler drift')
    need(read(PROMPTS)['questions'] == [t['prompt'] for t, _ in development()], 'Development drift')
    evidence = read(EVIDENCE)
    for i, seed in enumerate(SEEDS, 1):
        need(sha(TRAIN / f'{seed}.npz') == manifest['batches'][str(seed)], 'Schedule drift')
        outputs(PRIOR / f'small{i}/1800.jsonl', 1021, evidence['training'][f'small{i}']['1800'])
    return dict(development=1021, probe=128, schedules=manifest['batches'])


def tensor_index(stream):
    size = int.from_bytes(stream.read(8), 'little')
    need(0 < size <= 2**20, 'Invalid tensor header')
    header = json.loads(stream.read(size))
    header.pop('__metadata__', None)
    return 8 + size, header


def check_endpoint(path, frozen):
    check_weights(path)
    with path.open('rb') as current, gap.WEIGHTS.open('rb') as original:
        a, now = tensor_index(current)
        b, before = tensor_index(original)
        need(now.keys() == before.keys(), 'Parameter set drift')
        changed = set()
        for key, desc in before.items():
            item = now[key]
            need(
                item['shape'] == desc['shape'] and item['dtype'] == desc['dtype'] == 'F32', 'Parameter drift'
            )

            def load(stream, base, tensor):
                start, end = tensor['data_offsets']
                stream.seek(base + start)
                return stream.read(end - start)

            if load(current, a, item) != load(original, b, desc):
                changed.add(key)
        expected = {k for k in before if not (frozen and k.startswith(FROZEN))}
        need(changed == expected, 'Unexpected updated tensors')
        return sum(math.prod(before[k]['shape']) for k in changed)


def audit_fit(folder, result):
    name = folder.name
    path = folder / 'model.safetensors'
    log = folder / 'steps.jsonl'
    need(sha(path) == result['weights'] and sha(log) == result['steps'], 'Training drift')
    need(
        check_endpoint(path, name.startswith('frozen')) == trainable(name) == result['trainable'],
        'Trainable size drift',
    )
    counts = defaultdict(Counter)
    tokens = targets = 0
    seconds = 0
    stream = long_data.batches(TRAIN, seed_for(name), RECIPE['updates'])
    for i, (line, (task, ids, _, n, t)) in enumerate(
        zip(log.read_bytes().splitlines(), stream, strict=True), 1
    ):
        row = json.loads(line)
        tokens += n
        targets += t
        need(
            row['step'] == i
            and row['task'] == task
            and row['lr'] == rate(name, i)
            and row['tokens'] == tokens
            and row['targets'] == targets
            and seconds < row['seconds']
            and math.isfinite(row['loss'])
            and 0 <= row['norm'] < math.inf,
            'Training record mismatch',
        )
        seconds = row['seconds']
        counts[task].update(steps=1, examples=len(ids), tokens=n, targets=t, clipped=int(row['norm'] > 1))
    need(
        seconds == result['train_seconds']
        and result['peak_mib'] > 0
        and {k: v['steps'] for k, v in counts.items()} == dict(option=1260, span=270, language=270),
        'Incomplete fit',
    )
    return dict(
        by_objective=counts, tokens=tokens, targets=targets, positions_per_second=round(tokens / seconds, 2)
    )


def retained(new, base):
    return new['correct'] > base['correct'] and all(
        new['by_route'][k]['correct'] >= base['by_route'][k]['correct'] for k in ('option', 'span')
    )


def report(run, plan, timings):
    results = read(run / 'training.json')
    need(
        set(results) == set(ARMS) and timings['ablation']['observed_training_steps'] == 10800,
        'Incomplete monitoring',
    )
    dev = development()
    probe = read(PROMPTS)['probe']
    scorer = legacy_scorer()
    control = baseline()
    sources = [t['source'] for t, _ in dev]
    choices = [i for i, row in enumerate(control) if row['method'] == 'option']
    hits = {}
    metrics = {}
    old = read(EVIDENCE)

    def score(name, rows):
        need(all(a['method'] == b['method'] for a, b in zip(control, rows, strict=True)), 'Routing drift')
        data, hits[name] = breadth(dev, rows, scorer)
        metrics[name] = dict(**data, by_route=previous.routes(rows, hits[name]))

    score('start', control)
    need(metrics['start']['correct'] == 434, 'Changed start')
    for i in ('1', '2'):
        rows, _ = outputs(PRIOR / f'small{i}/1800.jsonl', 1021, old['training']['small' + i]['1800'])
        score('margin' + i, rows)
        need(
            metrics['margin' + i]['by_route'] == old['development']['metrics']['small' + i]['by_route'],
            'Control drift',
        )
    for name in ARMS:
        item = results[name]
        training = audit_fit(run / name, item)
        probes = {}
        for step in ('600', '1200'):
            rows, _ = outputs(run / name / (step + '.jsonl'), len(probe), item[step])
            probes[step] = breadth([dev[j] for j in probe], rows, scorer)[0]['correct']
        rows, elapsed = outputs(run / name / '1800.jsonl', 1021, item['1800'])
        score(name, rows)
        probes['1800'] = sum(hits[name][j] for j in probe)
        metrics[name].update(training=training, probes=probes, inference_seconds=round(elapsed, 4))
    paired = {}
    for name in ARMS:
        for base in (COMPARISONS[name[:-1]] + name[-1], 'start'):
            a, b = hits[base], hits[name]
            paired[name + '_vs_' + base] = dict(
                overall=delta(sources, a, b),
                choices=delta(*[[v[j] for j in choices] for v in (sources, a, b)]),
                retained=retained(metrics[name], metrics[base]),
            )
    promising = {
        k: all(paired[k + i + '_vs_' + v + i]['retained'] for i in ('1', '2')) for k, v in COMPARISONS.items()
    }
    return dict(
        coverage=plan['coverage'], training=results, metrics=metrics, paired=paired, promising=promising
    )
