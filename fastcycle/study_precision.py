"""Fresh display questions for bounded two-track studies."""

import hashlib
import shutil
from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import normalized
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import horizon_data, retired_matched, retired_passage, study_passage, study_rival
from . import study_tandem as prior
from . import tandem_data as data
from .run import verify
from .study_joint import parent

SOURCES = ('aqua_rat', 'race')


def draw(run, tok, inventory, seed):
    retired, practice, stems = inventory.exclusions()
    offsets = Counter()
    rows = []
    for r in data.records(run):
        if r['split'] == 'dev':
            s = r['source']
            rows.append((s, offsets[s], r))
            offsets[s] += 1
    need(len(rows) == data.SPLITS['dev'], 'Incomplete development scan')
    blocked, _ = study_rival.blocked_rows(rows, set(), retired, practice, retired_matched.exclusions(), stems)
    with np.load(run / 'keep.npz', allow_pickle=False) as archive:
        masks = {s: archive[s + '.dev'] for s in SOURCES}
    need(all(len(masks[s]) == offsets[s] for s in SOURCES), 'Invalid mask alignment')
    refs = defaultdict(set)
    pool = []
    counts = {s: Counter() for s in SOURCES}
    groups = {s: set() for s in SOURCES}
    for s, i, r in rows:
        if s not in SOURCES:
            continue
        p, g = r['prompt'], r['group']
        if not masks[s][i] or g in blocked:
            counts[s]['excluded'] += 1
            continue
        item = data.parse_options(p)
        if not item or item.kind != 'display' or not 4 <= len(item.texts) <= 8 or data.quality(item):
            counts[s]['format_or_overlap'] += 1
            continue
        target = item.target(r['answer'])
        stem = normalized(item.stem)
        if target is None or not stem or stem in stems:
            counts[s]['format_or_overlap'] += 1
            continue
        key = (stem, tuple(sorted(map(normalized, item.texts))))
        refs[key].add(normalized(item.texts[target]))
        if not data.encode_options(tok, item) or not data.encode_options(tok, replace(item, stem='')):
            counts[s]['context'] += 1
            continue
        pool.append((s, g, p, target, key))
    eligible = []
    for s, g, p, target, key in pool:
        if len(refs[key]) != 1:
            counts[s]['format_or_overlap'] += 1
            continue
        counts[s]['eligible_rows'] += 1
        groups[s].add(g)
        eligible.append((s, g, p, target, key[0]))
    table = {
        s: dict(counts=counts[s], rows=offsets[s], groups=len(groups[s]), upper=min(48, len(groups[s])))
        for s in SOURCES
    }
    return horizon_data.select(eligible, table, seed, quota=48, minimum=96, min_sources=2), table


RUN = ROOT / 'runs/precision-2027-01-02'
REPORT = ROOT / 'reports' / RUN.name
PARENT = study_passage.RUN / '351m'
FOLDER = PARENT / 'checkpoint-0006778'
RECEIPT = study_passage.REPORT / 'aggregate.json'
PHASE = prior.PHASE
RECIPE = dict(
    prior.RECIPE,
    seconds=900,
    active_seconds=60,
    warmup=8,
    snapshot=32,
    shutdown_reserve=90,
    panel_seed=27010291,
    bootstrap_seed=27010292,
    restore='351m/checkpoint-0006778',
    parent_step=6778,
    parent_tokens=11284788,
    parent_plan='5cba7b87644f124032b3804711fa0202a0903f8b884150526422a2eb6e059eee',
)
FILES = prior.FILES


def worker(phase):
    need(phase == PHASE, 'Invalid phase')
    return 'fastcycle.precision_worker'


def inputs(run):
    need(run == RUN and run.resolve() == run, 'Invalid directory')
    return [
        *study_passage.inputs(study_passage.RUN),
        study_passage.RUN / 'plan.json',
        study_passage.REPORT / 'preparation.json',
        *(
            ROOT / 'fastcycle' / (p + '.py')
            for p in (
                'study_passage',
                'retired_passage',
                'horizons',
                'horizon_data',
                'mixed_step',
                'precision_worker',
            )
        ),
        REPORT / 'PROTOCOL.md',
        RECEIPT,
        PARENT / 'latest.json',
        *(FOLDER / p for p in ('model.safetensors', 'optimizer.npz', 'state.json', 'model_config.json')),
        *(run / p for p in FILES),
    ]


def validate_parent():
    return horizon_data.validate_parent(PARENT, FOLDER, RECEIPT, RECIPE)


def prepare(run):
    need(run == RUN, 'Wrong run')
    plan = verify(study_passage, study_passage.RUN, RECIPE['parent_plan'])
    validate_parent()
    for p in ('keep.npz', 'training.json'):
        shutil.copyfile(study_passage.RUN / p, run / p)
        need(sha(run / p) == plan['inputs'][str(study_passage.RUN / p)], 'Training data changed')
    tok = load_tokenizer(parent())
    panel, table = draw(run, tok, retired_passage, RECIPE['panel_seed'])
    coverage = {k: plan['coverage'][k] for k in ('dev', 'train', 'choice_train')}
    coverage.update(
        items=len(panel),
        choice_dev=Counter(s for s, _, _, _ in panel),
        capacity=table,
        option_counts=Counter(str(len(data.parse_options(p).texts)) for _, _, p, _ in panel),
    )
    write(run / 'retire.json', [[g, p] for _, g, p, _ in panel])
    write(run / 'requests.json', [p for _, _, p, _ in panel])
    write(run / 'labels.json', [[s, y] for s, _, _, y in panel])
    write(run / 'coverage.json', coverage)
    return coverage


MODES = ('fp32', 'bf16')
ARMS = tuple((n, m) for n in prior.TRACKS for m in MODES)


def pick(times, limit=60):
    sizes = [n for n in prior.TRACKS if any(times[n, m] < limit for m in MODES)]
    if not sizes:
        return None
    n = min(sizes, key=lambda n: sum(times[n, m] for m in MODES))
    return n, min(MODES, key=lambda m: times[n, m])


def fingerprint(batch):
    h = hashlib.sha256()
    for a in batch:
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def grade(run, lock):
    prompts = read(run / 'requests.json')
    guesses = {}
    for n, m in ARMS:
        key = n + '-' + m
        p = run / (key + '.npy')
        need(sha(p) == lock['journals'][key], 'Changed snapshot')
        guesses[n, m] = prior.predictions(np.load(p, allow_pickle=False), prompts)
    sources, ys = zip(*read(run / 'labels.json'), strict=True)
    scores = {}
    for n in prior.TRACKS:
        left, right = [guesses[n, m] for m in MODES]
        vectors = [[int(y == v) for y, v in zip(ys, col, strict=True)] for col in (left, right)]
        scores[n] = dict(
            paired=prior.delta(sources, *vectors),
            agreed=sum(a == b for a, b in zip(left, right, strict=True)),
        )
    return scores


def speed(left, right):
    end = min(len(left), len(right))
    need(end >= RECIPE['snapshot'], 'Insufficient training')
    for a, b in zip(left, right):
        need(
            all(a[k] == b[k] for k in ('step', 'batch_hash', 'task', 'lr', 'new_tokens', 'targets')),
            'Not paired',
        )
    start = RECIPE['warmup']
    count = (end - start) // 4
    matched = [rows[start : start + 4 * count] for rows in (left, right)]
    blocks = np.array([[r['elapsed'] for r in rows] for rows in matched]).reshape(2, count, 4).sum(axis=2)
    need(np.isfinite(blocks).all() and (blocks > 0).all(), 'Invalid timing')
    tokens = sum(r['new_tokens'] for r in matched[0])
    sums = blocks.sum(axis=1)
    rng = np.random.default_rng(RECIPE['bootstrap_seed'])
    samples = blocks[:, rng.integers(count, size=(10000, count))].sum(axis=2)
    return dict(
        steps=count * 4,
        tokens=tokens,
        seconds=sums.tolist(),
        rates=(tokens / sums).tolist(),
        ratio=float(sums[0] / sums[1]),
        interval=np.percentile(samples[0] / samples[1], [2.5, 97.5]).tolist(),
    )
