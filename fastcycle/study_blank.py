"""Fresh display questions for a paired stem-ablation experiment."""

import random
import shutil
from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import normalized
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.choice_capacity import preflight
from tools.screen_report import read

from . import retired_matched, retired_rival, study_rival
from . import study_tandem as prior
from . import tandem_data as data
from .run import verify
from .study_joint import parent

RUN = ROOT / 'runs/blank-2027-01-02'
REPORT = ROOT / 'reports' / RUN.name
PARENT = study_rival.RUN / '351m'
FOLDER = PARENT / 'checkpoint-0003162'
RECEIPT = study_rival.REPORT / 'aggregate.json'
PHASE = prior.PHASE
SOURCES = ('aqua_rat', 'logiqa', 'medqa', 'race')
RECIPE = dict(
    prior.RECIPE,
    seconds=3000,
    active_seconds=600,
    panel_seed=27010241,
    uniform_penalty=0.5,
    restore='351m/checkpoint-0003162',
    parent_step=3162,
    parent_tokens=5265894,
    parent_plan='70616aac69908b22d42ff7493ddd60738b788c9de86c7d8aeae80085bab54893',
)
FILES = prior.FILES


def worker(phase):
    need(phase == PHASE, 'Invalid phase')
    return 'fastcycle.blank_worker'


def inputs(run):
    need(run == RUN and run.resolve() == run, 'Invalid directory')
    return [
        *study_rival.inputs(study_rival.RUN),
        study_rival.RUN / 'plan.json',
        study_rival.REPORT / 'preparation.json',
        ROOT / 'fastcycle/study_rival.py',
        ROOT / 'fastcycle/retired_rival.py',
        ROOT / 'tools/choice_capacity.py',
        ROOT / 'fastcycle/blank_worker.py',
        ROOT / 'fastcycle/paired_stage.py',
        REPORT / 'PROTOCOL.md',
        RECEIPT,
        PARENT / 'latest.json',
        *(FOLDER / p for p in ('model.safetensors', 'optimizer.npz', 'state.json', 'model_config.json')),
        *(run / p for p in FILES),
    ]


def validate_parent():
    result = read(RECEIPT)
    track = result['tracks']['351m']
    need(
        result['advance']['351m']
        and result['plan_sha256'] == RECIPE['parent_plan']
        and read(PARENT / 'latest.json') == {'checkpoint': FOLDER.name}
        and not (PARENT / 'best.json').exists()
        and track['checkpoint'] == FOLDER.name
        and track['cumulative_step'] == RECIPE['parent_step']
        and track['cumulative_tokens'] == RECIPE['parent_tokens'],
        'Bad 351M parent',
    )
    for p in ('model.safetensors', 'optimizer.npz', 'state.json', 'model_config.json'):
        need(
            (FOLDER / p).resolve() == FOLDER / p and sha(FOLDER / p) == track['hashes'][p],
            'Changed 351M parent',
        )
    state = read(FOLDER / 'state.json')
    need(
        state['signature'] == RECIPE['parent_plan']
        and state['step'] == RECIPE['parent_step']
        and state['tokens'] == RECIPE['parent_tokens'],
        'Unexpected restored counters',
    )
    return state


def select(candidates, table, *, quota=96, minimum=240, min_sources=3):
    preflight(table, quota=quota, minimum=minimum, min_sources=min_sources)
    random.Random(RECIPE['panel_seed']).shuffle(candidates)
    used = set()
    counts = Counter()
    panel = []
    for s, g, p, y, stem in candidates:
        keys = {('group', g), ('prompt', normalized(p)), ('stem', stem)}
        if b := data.body_key(p):
            keys.add(('body', b))
        if counts[s] >= quota or not used.isdisjoint(keys):
            continue
        used.update(keys)
        counts[s] += 1
        panel.append((s, g, p, y))
    need(len(panel) >= minimum and len(counts) >= min_sources, 'Insufficient independent panel')
    return panel


def draw(run, tok):
    retired, practice, stems = retired_rival.exclusions()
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
        s: dict(counts=counts[s], rows=offsets[s], groups=len(groups[s]), upper=min(96, len(groups[s])))
        for s in SOURCES
    }
    return select(eligible, table), table


def prepare(run):
    need(run == RUN, 'Wrong run')
    plan = verify(study_rival, study_rival.RUN, RECIPE['parent_plan'])
    validate_parent()
    for p in ('keep.npz', 'training.json'):
        shutil.copyfile(study_rival.RUN / p, run / p)
        need(sha(run / p) == plan['inputs'][str(study_rival.RUN / p)], 'Training data changed')
    panel, table = draw(run, load_tokenizer(parent()))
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


def score(run, digest):
    lock = read(run / 'locked.json')
    need(
        lock['plan'] == digest
        and set(lock['controls'])
        == set(lock['journals'])
        == {k + '-' + t for k in prior.TRACKS for t in ('start', 'end')},
        'Incomplete endpoints',
    )
    prompts = read(run / 'requests.json')
    decisions = {}
    for key, h in lock['controls'].items():
        path = run / (key + '-empty.npy')
        need(sha(path) == h, 'Changed control')
        scores = np.load(path, allow_pickle=False)
        pred = prior.predictions(scores, prompts)
        confidence = []
        for p, row in zip(prompts, scores, strict=True):
            n = len(data.parse_options(p).texts)
            mean = row[:, :n].astype(np.float64).mean(axis=0)
            confidence.append(float(1 / np.exp(mean - mean.max()).sum()))
        decisions[key] = (pred, float(np.mean(confidence)))
    results = prior.score(run, digest)
    labels = read(run / 'labels.json')
    for name, row in results.items():
        row['empty'] = {}
        for phase, col in [('start', 'baseline'), ('end', 'candidate')]:
            pred, confidence = decisions[name + '-' + phase]
            hits = sum(y == p for (_, y), p in zip(labels, pred, strict=True))
            row['empty'][phase] = dict(
                correct=hits, confidence=confidence, full_minus_empty=row['paired'][col] - hits
            )
    return results
