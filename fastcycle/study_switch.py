"""Fresh display questions for a shared-answer matching experiment."""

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

from . import quartets, retired_blank, retired_matched, study_blank, study_rival
from . import study_tandem as prior
from . import tandem_data as data
from .run import verify
from .study_joint import parent

RUN = ROOT / 'runs/switch-2027-01-02'
REPORT = ROOT / 'reports' / RUN.name
PARENT = study_blank.RUN / '351m'
FOLDER = PARENT / 'checkpoint-0003866'
RECEIPT = study_blank.REPORT / 'aggregate.json'
PHASE = prior.PHASE
SOURCES = ('aqua_rat', 'logiqa', 'medqa', 'race')
RECIPE = dict(
    prior.RECIPE,
    seconds=3000,
    active_seconds=600,
    panel_seed=27010271,
    quartet_seed=27010270,
    restore='351m/checkpoint-0003866',
    parent_step=3866,
    parent_tokens=6431498,
    parent_plan='08c51a9b6a441529eadb5a69867cd158cb9602ee357d1f7f41c699c3c8420672',
)
FILES = prior.FILES
score = study_blank.score


def worker(phase):
    need(phase == PHASE, 'Invalid phase')
    return 'fastcycle.switch_worker'


def inputs(run):
    need(run == RUN and run.resolve() == run, 'Invalid directory')
    return [
        *study_blank.inputs(study_blank.RUN),
        study_blank.RUN / 'plan.json',
        study_blank.REPORT / 'preparation.json',
        ROOT / 'fastcycle/study_blank.py',
        ROOT / 'fastcycle/retired_blank.py',
        ROOT / 'fastcycle/quartets.py',
        ROOT / 'fastcycle/supervised.py',
        ROOT / 'fastcycle/switch_worker.py',
        ROOT / 'fastcycle/campaign.py',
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


def select(candidates, table, *, quota=64, minimum=256, min_sources=4):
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
    retired, practice, stems = retired_blank.exclusions()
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
        s: dict(counts=counts[s], rows=offsets[s], groups=len(groups[s]), upper=min(64, len(groups[s])))
        for s in SOURCES
    }
    return select(eligible, table), table


def prepare(run):
    need(run == RUN, 'Wrong run')
    plan = verify(study_blank, study_blank.RUN, RECIPE['parent_plan'])
    validate_parent()
    for p in ('keep.npz', 'training.json'):
        shutil.copyfile(study_blank.RUN / p, run / p)
        need(sha(run / p) == plan['inputs'][str(study_blank.RUN / p)], 'Training data changed')
    tok = load_tokenizer(parent())
    groups = quartets.build(read(run / 'training.json'), tok, RECIPE['quartet_seed'])
    panel, table = draw(run, tok)
    coverage = {k: plan['coverage'][k] for k in ('dev', 'train', 'choice_train')}
    coverage.update(
        items=len(panel),
        quartets=quartets.inventory(groups),
        choice_dev=Counter(s for s, _, _, _ in panel),
        capacity=table,
        option_counts=Counter(str(len(data.parse_options(p).texts)) for _, _, p, _ in panel),
    )
    write(run / 'retire.json', [[g, p] for _, g, p, _ in panel])
    write(run / 'requests.json', [p for _, _, p, _ in panel])
    write(run / 'labels.json', [[s, y] for s, _, _, y in panel])
    write(run / 'coverage.json', coverage)
    return coverage
