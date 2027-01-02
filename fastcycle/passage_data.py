"""Construct matched questions from distinct spans in one filtered training passage."""

import random
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from benchmark_eval.tasks import normalized
from screening.prepare import need

from . import retired_matched, retired_switch, study_rival
from .options import Options, encode_options
from .span_data import parse
from .tandem_data import WIDTHS, body_key, records


def quartet(rows, tok):
    questions, answers = zip(*rows, strict=True)
    texts = tuple(map(normalized, answers))
    if any(not a or a in b or b in a for a, b in combinations(texts, 2)):
        return None
    parts = [parse(q) for q in questions]
    if not all(parts) or len({p[1] for p in parts}) != 1:
        return None
    qs = {normalized(q) for q, _ in parts}
    if len(qs) != 4 or any(a in q for q in qs for a in texts):
        return None
    if any(a not in parts[0][1] for a in answers):
        return None
    items = tuple(encode_options(tok, Options(q, answers, answers, 'display')) for q in questions)
    if not all(items) or max(map(len, items)) > 512:
        return None
    if len({tuple(item.prefix) for item in items}) != 4 or len(set(map(tuple, items[0].options))) != 4:
        return None
    return items


def pool(draw, tok):
    buckets = defaultdict(list)
    for rows in draw:
        items = quartet(rows, tok)
        need(items is not None, 'Invalid passage batch')
        width = next(w for w in WIDTHS if max(map(len, items)) <= w)
        buckets['squad', width].append(items)
    return dict(buckets)


def choose(groups, tok, seed):
    rng = random.Random(seed)
    draw = []
    for rows in groups.values():
        counts = Counter(normalized(p) for p, _ in rows)
        unique = [r for r in rows if counts[normalized(r[0])] == 1]
        if len(unique) < 4:
            continue
        rng.shuffle(unique)
        for group in combinations(unique[:8], 4):
            if quartet(group, tok):
                draw.append([list(r) for r in group])
                break
    return draw


def draw(run, tok, seed):
    retired, practice, stems = retired_switch.exclusions()
    held = set(retired[2])
    for r in records(run, 'confirmation.jsonl'):
        need(r['split'] == 'confirmation', 'Bad split')
        if b := body_key(r['prompt']):
            held.add(b)
    rows = []
    for r in records(run):
        if r['split'] == 'dev':
            if b := body_key(r['prompt']):
                held.add(b)
        elif r['source'] == 'squad':
            need(r['split'] == 'train', 'Invalid provenance')
            rows.append(('squad', len(rows), r))
    blocked, _ = study_rival.blocked_rows(rows, set(), retired, practice, retired_matched.exclusions(), stems)
    with np.load(run / 'keep.npz', allow_pickle=False) as archive:
        mask = archive['squad.train']
    need(len(mask) == len(rows) and mask.dtype == bool, 'Passage mask drift')
    held.update(body_key(r['prompt']) for _, i, r in rows if not mask[i] or r['group'] in blocked)
    groups = defaultdict(list)
    for _, i, r in rows:
        prompt, answer = r['prompt'], r['answer']
        body = body_key(prompt)
        if body and body not in held and mask[i] and r['group'] not in blocked:
            groups[body].append((prompt, answer))
    selected = choose(groups, tok, seed)
    need(len(selected) >= 500, 'Too few eligible passages')
    return selected
