"""One private, replayable new-group panel with both previous panels excluded."""

import json
import random
from collections import Counter, defaultdict

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import legacy_scorer, normalized
from screening.prepare import DATA, need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from .adapter_panel import SPLITS, exclusions
from .align_data import EXTERNAL
from .replication_panel import body_key, eligible
from .study_joint import parent

BLIND = ROOT / 'runs/blind-2026-12-30/requests.json'
BLIND_SHA = '9ff82eb992c90b8c625c1911ca4426cfe46e3624eb72a0212306b86ef51a3217'
QUOTA = 8


def block_prior(groups, prompts, bodies):
    need(sha(BLIND) == BLIND_SHA, 'Changed exclusion list')
    previous = read(BLIND)
    need(len(previous) == 816, 'Missing exclusions')
    prompts.update(normalized(p) for p in previous)
    bodies.update(b for p in previous if (b := body_key(p)))
    return groups, prompts, bodies


def collect(seed):
    groups, prompts, bodies = block_prior(*exclusions())
    rng = random.Random(seed)
    tok = load_tokenizer(parent())
    scorer = legacy_scorer()
    pool = defaultdict(list)
    candidates = set()
    passages = set()
    candidate_groups = set()
    with (DATA / 'records.jsonl').open() as stream:
        for line in stream:
            if '"dev"' not in line:
                continue
            row = json.loads(line)
            if row['split'] != 'dev':
                continue
            q, b = normalized(row['prompt']), body_key(row['prompt'])
            if q in prompts or b in bodies:
                groups.add(row['group'])
            if row['source'] not in EXTERNAL:
                pool[row['source']].append(row)
                candidates.add(q)
                candidate_groups.add(row['group'])
                if b:
                    passages.add(b)
    scanned = Counter()
    for name in ('records.jsonl', 'confirmation.jsonl'):
        with (DATA / name).open() as stream:
            for line in stream:
                row = json.loads(line)
                scanned[row['split']] += 1
                if row['split'] == 'dev':
                    continue
                if row['group'] in candidate_groups:
                    groups.add(row['group'])
                if (q := normalized(row['prompt'])) in candidates:
                    prompts.add(q)
                if (b := body_key(row['prompt'])) in passages:
                    bodies.add(b)
    need(scanned == SPLITS, 'Split drift')
    selected = []
    counts = Counter()
    for src in sorted(pool):
        rng.shuffle(pool[src])
        for r in pool[src]:
            p = r['prompt']
            q, b = normalized(p), body_key(p)
            if r['group'] in groups or q in prompts or b in bodies or not eligible(r, tok, scorer):
                continue
            selected.append(r)
            counts[src] += 1
            groups.add(r['group'])
            prompts.add(q)
            if b:
                bodies.add(b)
            if counts[src] == QUOTA:
                break
    rng.shuffle(selected)
    need(len({r['group'] for r in selected}) == len(selected) >= 120, 'Insufficient independent groups')
    return selected, dict(
        items=len(selected),
        sources=len(counts),
        by_source=counts,
        scanned=scanned,
        missing=sorted(set(pool) - set(counts)),
    )
