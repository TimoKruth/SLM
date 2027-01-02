"""Fresh display questions for bounded two-track studies."""

import random
from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np

from benchmark_eval.storage import sha
from benchmark_eval.tasks import normalized
from screening.prepare import need
from tools.choice_capacity import preflight
from tools.screen_report import read

from . import retired_matched, study_rival
from . import tandem_data as data

SOURCES = ('aqua_rat', 'logiqa', 'medqa', 'race')


def validate_parent(parent, folder, receipt, recipe):
    result = read(receipt)
    track = result['tracks']['351m']
    need(
        result['advance']['351m']
        and result['plan_sha256'] == recipe['parent_plan']
        and read(parent / 'latest.json') == {'checkpoint': folder.name}
        and not (parent / 'best.json').exists()
        and track['checkpoint'] == folder.name
        and track['cumulative_step'] == recipe['parent_step']
        and track['cumulative_tokens'] == recipe['parent_tokens'],
        'Bad 351M parent',
    )
    for p in ('model.safetensors', 'optimizer.npz', 'state.json', 'model_config.json'):
        need(
            (folder / p).resolve() == folder / p and sha(folder / p) == track['hashes'][p],
            'Changed 351M parent',
        )
    state = read(folder / 'state.json')
    need(
        state['signature'] == recipe['parent_plan']
        and state['step'] == recipe['parent_step']
        and state['tokens'] == recipe['parent_tokens'],
        'Unexpected restored counters',
    )
    return state


def select(candidates, table, seed, *, quota=64, minimum=256, min_sources=4):
    preflight(table, quota=quota, minimum=minimum, min_sources=min_sources)
    random.Random(seed).shuffle(candidates)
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
        s: dict(counts=counts[s], rows=offsets[s], groups=len(groups[s]), upper=min(64, len(groups[s])))
        for s in SOURCES
    }
    return select(eligible, table, seed), table
