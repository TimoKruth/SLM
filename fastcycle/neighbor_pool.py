"""One private training draw with high overlap only on the reserved pair edges."""

import json
import random
from collections import defaultdict
from itertools import combinations
from statistics import median

from benchmark_eval.storage import sha
from benchmark_eval.tasks import normalized
from screening.prepare import DATA, need
from tools.screen_report import read

from . import acquisition_data as old
from . import author_data, retired_external, retired_panels, study_acquisition, study_scale
from .fact_pool import words
from .learning_data import FACT_HEADER, fact
from .long_panel import grams
from .replication_panel import body_key

PREFIX = 'Please answer this question. '
STOP = frozenset(
    'who what which where how why when whose whom that this these those and the for from with into was were are has have had did does can could would his her its their one first name called known'.split()
)


def terms(question):
    return {t for t in words(question).split() if len(t) >= 3 and t not in STOP}


def similarity(a, b):
    return len(a & b) / len(a | b)


def pool(tok):
    groups, prompts, bodies = retired_panels.exclusions()
    blocked = retired_external.exclusions()
    previous, answers = old.previous(tok)
    prompts.update(previous)
    for path, digest in (
        (study_acquisition.FACTS, study_acquisition.RECIPE['facts']),
        (study_scale.COHORT, read(study_scale.RUN / 'plan.json')['inputs'][str(study_scale.COHORT)]),
    ):
        need(sha(path) == digest, 'Old cohort changed')
        for r in read(path):
            groups.add(r['group'])
            answers.add(normalized(r['answer']))
            prompts.update(normalized(q) for q in r['questions'])
    path = DATA / 'records.jsonl'
    for g, p in retired_panels.development_rows(path):
        groups.add(g)
        prompts.add(normalized(p))
    with (DATA / 'confirmation.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            groups.add(r['group'])
            prompts.add(normalized(r['prompt']))
    candidates = []
    refs = defaultdict(set)
    with path.open() as stream:
        for line in stream:
            if '"triviaqa"' not in line:
                continue
            r = json.loads(line)
            if r['source'] != 'triviaqa' or r['split'] != 'train':
                continue
            need(r['original_split'] == 'train', 'Invalid provenance')
            p, a, g = r['prompt'], r['answer'], r['group']
            q = p.removeprefix(FACT_HEADER)
            refs[words(q)].add(words(a))
            if normalized(p) in prompts or normalized(q) in prompts:
                groups.add(g)
            if (
                not q.endswith('?')
                or q.count('?') != 1
                or '\n' in q
                or len(terms(q)) < 3
                or not words(a)
                or normalized(a) in answers
                or g in groups
                or len(tok.encode(q).ids) > 36
                or not fact(tok, p, a)
            ):
                continue
            if any(
                normalized(t) in prompts or body_key(t) in bodies or not blocked.isdisjoint(grams(t))
                for t in (p, q, PREFIX + q, FACT_HEADER + PREFIX + q)
            ):
                continue
            candidates.append(dict(group=g, answer=a, questions=[q, q, PREFIX + q]))
    return [r for r in candidates if r['group'] not in groups and len(refs[words(r['questions'][0])]) == 1]


def edges(keys):
    postings = defaultdict(list)
    for i, bag in enumerate(keys):
        for t in bag:
            postings[t].append(i)
    possible = set()
    for ids in postings.values():
        if len(ids) <= 100:
            possible.update(combinations(ids, 2))
    return [
        (i, j)
        for i, j in sorted(possible)
        if len(keys[i] & keys[j]) >= 2 and 0.4 <= similarity(keys[i], keys[j]) < 1
    ]


def unambiguous(rows, groups, targets, texts):
    if rows[0]['group'] == rows[1]['group'] or any(r['group'] in groups for r in rows):
        return False
    new = {' ' + words(r['answer']) + ' ' for r in rows}
    qs = {' ' + words(q) + ' ' for r in rows for q in r['questions']}
    return (
        len(new) == 2
        and len(qs) == 4
        and new.isdisjoint(targets)
        and qs.isdisjoint(texts)
        and not any(a in t for a in new for t in texts | qs)
        and not any(a in t for a in targets for t in qs)
    )


def select(rows):
    keys = [terms(r['questions'][0]) for r in rows]
    candidates = edges(keys)
    random.Random(311260).shuffle(candidates)
    partners = defaultdict(set)
    for k in (0, 1):
        for a, b in author_data.matching(k):
            partners[a].add(b)
            partners[b].add(a)
    result = []
    chosen = {}
    groups, targets, texts = set(), set(), set()
    held = author_data.matching(2)
    summary = []
    for i, j in candidates:
        a, b = held[len(chosen) // 2]
        if any(
            similarity(keys[v], keys[chosen[u]]) >= 0.4
            for pos, v in ((a, i), (b, j))
            for u in partners[pos]
            if u in chosen
        ):
            continue
        pair = rows[i], rows[j]
        if not unambiguous(pair, groups, targets, texts):
            continue
        chosen[a], chosen[b] = i, j
        summary.append(similarity(keys[i], keys[j]))
        for r in pair:
            groups.add(r['group'])
            targets.add(' ' + words(r['answer']) + ' ')
            texts.update(' ' + words(q) + ' ' for q in r['questions'])
        if len(chosen) == 96:
            result.extend(rows[chosen[k]] for k in range(96))
            chosen.clear()
        if len(result) == 192:
            break
    need(len(result) == 192, 'Insufficient disjoint edges')
    return result, dict(
        eligible=len(rows),
        edges=len(candidates),
        pairs=len(summary),
        minimum=min(summary),
        median=median(summary),
        maximum=max(summary),
    )
