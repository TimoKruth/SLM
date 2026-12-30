"""Fresh internal groups for one locked assessment after model development."""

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
from .gap_panel import block_prior
from .learning_data import exclusions as retired_grams
from .long_panel import grams
from .replication_panel import SUFFIX, body_key, eligible
from .study_joint import parent

GAP = ROOT / 'runs/slm-gap-2026-12-30/requests.json'
GAP_HASH = 'de2820fdddb05ae5b48f68c158786eb847c4a6a3b615217c72114d01330a32b5'
QUOTA = 40


def retired():
    groups, prompts, bodies = block_prior(*exclusions())
    need(sha(GAP) == GAP_HASH, 'Prior exclusion list drift')
    items = read(GAP)
    need(len(items) == 216 and all(r['prompt'].endswith(SUFFIX) for r in items), 'Bad exclusion format')
    for row in items:
        prompt = row['prompt'].removesuffix(SUFFIX)
        prompts.add(normalized(prompt))
        if body := body_key(prompt):
            bodies.add(body)
    return groups, prompts, bodies


def screen():
    groups, prompts, bodies = retired()
    blocked = retired_grams()
    pool = defaultdict(list)
    candidates = set()
    passages = set()
    group_ids = set()
    with (DATA / 'records.jsonl').open() as stream:
        for line in stream:
            if '"dev"' not in line:
                continue
            row = json.loads(line)
            if row['split'] != 'dev':
                continue
            p = row['prompt']
            q, b = normalized(p), body_key(p)
            if q in prompts or b in bodies or not blocked.isdisjoint(grams(p)):
                groups.add(row['group'])
            if row['source'] not in EXTERNAL:
                pool[row['source']].append(row)
                candidates.add(q)
                group_ids.add(row['group'])
                if b:
                    passages.add(b)
    scanned = Counter()
    for filename in ('records.jsonl', 'confirmation.jsonl'):
        with (DATA / filename).open() as stream:
            for line in stream:
                row = json.loads(line)
                scanned[row['split']] += 1
                if row['split'] == 'dev':
                    continue
                if row['group'] in group_ids:
                    groups.add(row['group'])
                if (q := normalized(row['prompt'])) in candidates:
                    prompts.add(q)
                if (b := body_key(row['prompt'])) in passages:
                    bodies.add(b)
    need(scanned == SPLITS and sum(map(len, pool.values())) > 0, 'Missing split coverage')
    return pool, groups, prompts, bodies


def draw(pool, groups, prompts, bodies, seed, accept, quota):
    rng = random.Random(seed)
    selected = []
    counts = Counter()
    for source in sorted(pool):
        rows = pool[source].copy()
        rng.shuffle(rows)
        for row in rows:
            text = row['prompt']
            q, b = normalized(text), body_key(text)
            if row['group'] in groups or q in prompts or b in bodies or not accept(row):
                continue
            selected.append(row)
            counts[source] += 1
            groups.add(row['group'])
            prompts.add(q)
            if b:
                bodies.add(b)
            if counts[source] == quota:
                break
    rng.shuffle(selected)
    return selected, dict(
        items=len(selected),
        sources=len(counts),
        by_source=counts,
        missing=sorted(set(pool) - set(counts)),
        shortfall={k: quota - counts[k] for k in sorted(pool) if counts[k] < quota},
    )


def collect(seed):
    tok = load_tokenizer(parent())
    scorer = legacy_scorer()
    rows, info = draw(*screen(), seed, lambda row: eligible(row, tok, scorer), QUOTA)
    need(
        len(rows) == len({r['group'] for r in rows}) >= 300 and info['sources'] >= 15,
        'Insufficient independent groups',
    )
    return rows, info
