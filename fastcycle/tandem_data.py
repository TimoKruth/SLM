"""Fresh47 masks and order-independent choice data shared by both training tracks."""

import json
import random
import time
from collections import Counter, defaultdict

import numpy as np

from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import normalized
from screening.prepare import DATA, need
from tools.screen_report import read

from . import retired_interleave, retired_matched
from .adapter_panel import SPLITS
from .bounded_pool import offer
from .learning_data import quality
from .options import encode_options, parse_options
from .power_budget import action, sample
from .replication_panel import body_key
from .scratch_data import MANIFEST, excluded

SOURCES = ('aqua_rat', 'commonsenseqa', 'cosmos_qa', 'logiqa', 'medqa', 'openbookqa', 'qasc', 'race')
SEED = 27010300
WIDTHS = (128, 256, 512, 1024)


def records(run, name='records.jsonl'):
    with (DATA / name).open() as stream:
        for i, line in enumerate(stream):
            if i % 50000 == 0:
                need(
                    not (run / 'STOP').exists() and action(sample(time.time())) != 'stop', 'Preparation guard'
                )
            r = json.loads(line)
            need(r['original_split'] == 'train', 'Invalid provenance')
            yield r


def identity(p):
    item = parse_options(p)
    return normalized(item.stem) if item else None


def build(run, tok):
    need(sha(DATA / 'manifest.json') == MANIFEST, 'Bad data release')
    retired, practice = retired_interleave.exclusions()
    groups, prompts, bodies = retired
    counts = Counter()
    held_stems = set()
    for r in records(run, 'confirmation.jsonl'):
        need(r['split'] == 'confirmation', 'Invalid holdout')
        counts['confirmation'] += 1
        groups.add(r['group'])
        p = r['prompt']
        prompts.add(normalized(p))
        if b := body_key(p):
            bodies.add(b)
        if r['source'] in SOURCES:
            held_stems.add(identity(p))
    dev_keys = set()

    def scan():
        for r in records(run):
            counts[r['split']] += 1
            if r['split'] == 'dev':
                p = r['prompt']
                dev_keys.update([('group', r['group']), ('prompt', normalized(p))])
                if b := body_key(p):
                    dev_keys.add(('body', b))
                if r['source'] in SOURCES:
                    dev_keys.add(('stem', identity(p)))
            yield r

    blocked = excluded(scan(), retired, retired_matched.exclusions(), practice)
    need(counts == SPLITS, 'Incomplete scan')
    cross = set()
    candidates = defaultdict(list)
    refs = defaultdict(set)
    keep = {
        k: np.zeros(v['records'], dtype=bool)
        for k, v in read(DATA / 'manifest.json')['counts'].items()
        if k.endswith(('.train', '.dev')) and v['records']
    }
    indices = Counter()
    for r in records(run):
        s, p, g, split = r['source'], r['prompt'], r['group'], r['split']
        name = s + '.' + split
        i = indices[name]
        indices[name] += 1
        item = parse_options(p) if s in SOURCES else None
        stem = normalized(item.stem) if item else None
        keys = [('group', g), ('prompt', normalized(p)), ('body', body_key(p))]
        if stem:
            keys.append(('stem', stem))
        if split == 'train':
            overlap = dev_keys.intersection(keys)
            cross.update(overlap)
            if overlap:
                continue
        if g in blocked or (stem and stem in held_stems):
            continue
        keep[name][i] = True
        if not item or not 4 <= len(item.texts) <= 8 or quality(item):
            continue
        target = item.target(r['answer'])
        if target is None:
            continue
        key = (stem, tuple(sorted(map(normalized, item.texts))))
        refs[key].add(normalized(item.texts[target]))
        candidates[split].append((s, g, p, target, key, keys))
    need(all(indices[k] == len(v) for k, v in keep.items()), 'Mask drift')
    # Remove any development sibling that collided with the training frame.
    if cross:
        offset = Counter()
        for r in records(run):
            if r['split'] != 'dev':
                continue
            s, p = r['source'], r['prompt']
            fields = [('group', r['group']), ('prompt', normalized(p)), ('body', body_key(p))]
            if s in SOURCES:
                fields.append(('stem', identity(p)))
            if not cross.isdisjoint(fields):
                keep[s + '.dev'][offset[s]] = False
            offset[s] += 1
    coverage = {}
    for split in ('train', 'dev'):
        names = {k.split('.')[0]: int(v.sum()) for k, v in keep.items() if k.endswith('.' + split)}
        coverage[split] = dict(
            records=sum(names.values()), by_source=names, sources=sum(v > 0 for v in names.values())
        )
    need(coverage['train']['sources'] == 47, 'Lost training source')
    rng = random.Random(SEED)
    pools = defaultdict(list)
    seen = set()
    counts = Counter()
    for s, g, p, target, key, fields in candidates['train']:
        if len(refs[key]) != 1 or key in seen:
            continue
        seen.add(key)
        counts[s] += 1
        offer(pools[s], (p, target), counts[s], 6000, rng)
    train = []
    for s in SOURCES:
        for p, target in pools[s]:
            item = encode_options(tok, parse_options(p))
            if item:
                train.append([s, p, target])
    rng.shuffle(candidates['dev'])
    selected = []
    used = set()
    dev = Counter()
    for s, g, p, target, key, fields in candidates['dev']:
        if dev[s] >= 48 or not cross.isdisjoint(fields) or len(refs[key]) != 1 or key in seen or g in used:
            continue
        if not encode_options(tok, parse_options(p)):
            continue
        used.add(g)
        seen.add(key)
        dev[s] += 1
        selected.append((s, g, p, target))
    need(len(selected) >= 160 and len(dev) >= 6 and len(train) >= 8000, 'Insufficient coverage')
    with (run / 'keep.npz').open('xb') as f:
        np.savez(f, **keep)
    coverage.update(choice_train=Counter(r[0] for r in train), choice_dev=dev, items=len(selected))
    write(run / 'coverage.json', coverage)
    write(run / 'training.json', train)
    write(run / 'requests.json', [p for _, _, p, _ in selected])
    write(run / 'retire.json', [[g, p] for _, g, p, _ in selected])
    write(run / 'labels.json', [[s, t] for s, _, _, t in selected])
    return coverage


def pool(rows, tok):
    buckets = defaultdict(list)
    for s, p, y in rows:
        item = encode_options(tok, parse_options(p))
        need(item and 0 <= y < len(item.options), 'Invalid training row')
        w = next(w for w in WIDTHS if len(item) <= w)
        buckets[s, w].append((item, y))
    return dict(buckets)


def choices(buckets, rng):
    sources = sorted({s for s, _ in buckets})
    s = sources[int(rng.integers(len(sources)))]
    widths = [w for w in WIDTHS if (s, w) in buckets]
    sizes = np.array([len(buckets[s, w]) for w in widths])
    w = int(rng.choice(widths, p=sizes / sizes.sum()))
    rows = buckets[s, w]
    ids = np.zeros((2048 // w, w), dtype=np.int32)
    labels = []
    for i, index in enumerate(rng.integers(len(rows), size=len(ids) // 2)):
        item, y = rows[index]
        order = rng.permutation(len(item.options)).tolist()
        for j, perm in enumerate((order, order[::-1])):
            seq, ends = item.ordered(perm)
            ids[2 * i + j, : len(seq)] = seq
            labels.append([y, *ends])
    return s, ids, np.asarray(labels, dtype=np.int32)
