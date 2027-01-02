"""Draw fresh display items under separate source quotas after sibling exclusions."""

import random
from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np

from benchmark_eval.tasks import normalized
from screening.prepare import need
from tools.choice_capacity import preflight

from . import retired_matched, study_rival
from . import tandem_data as data


def select(candidates, table, seed, quotas):
    need(
        quotas and set(table) == set(quotas) and all(type(n) is int and n > 0 for n in quotas.values()),
        'Invalid quotas',
    )
    preflight(table, quota=max(quotas.values()), minimum=sum(quotas.values()), min_sources=len(quotas))
    for s, n in quotas.items():
        need(table[s]['groups'] >= n, f'Insufficient groups for {s}')
    random.Random(seed).shuffle(candidates)
    used = set()
    counts = Counter()
    panel = []
    for s, g, p, y, stem in candidates:
        keys = {('group', g), ('prompt', normalized(p)), ('stem', stem)}
        if b := data.body_key(p):
            keys.add(('body', b))
        if counts[s] >= quotas[s] or not used.isdisjoint(keys):
            continue
        used.update(keys)
        counts[s] += 1
        panel.append((s, g, p, y))
    need(counts == quotas, 'Insufficient independent panel')
    return panel


def draw(run, tok, inventory, seed, quotas):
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
        masks = {s: archive[s + '.dev'] for s in quotas}
    need(all(len(masks[s]) == offsets[s] for s in quotas), 'Invalid mask alignment')
    refs = defaultdict(set)
    pool = []
    counts = {s: Counter() for s in quotas}
    groups = {s: set() for s in quotas}
    for s, i, r in rows:
        if s not in quotas:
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
        s: dict(
            counts=counts[s],
            rows=offsets[s],
            groups=len(groups[s]),
            upper=min(max(quotas.values()), len(groups[s])),
        )
        for s in quotas
    }
    return select(eligible, table, seed, quotas), table
