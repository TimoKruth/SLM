"""One private draw on changed routes only. Previous requests are exclusion data."""

import json
import random
from collections import Counter, defaultdict

from benchmark_eval.storage import sha
from benchmark_eval.tasks import legacy_scorer, load_tasks, normalized
from screening.prepare import DATA, DEV, need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from .joint_inference import method
from .replication_panel import PREVIOUS, SUFFIX, SUITE, body_key, eligible
from .study_fallback import SOURCES
from .study_transfer import parent

REQUEST_DIGEST = 'dd84c2dc6d7d0c48f58a9ab8389c607858c7ea5e7dfb4043e0d840cc091c15eb'
SPLITS = {'train': 2343583, 'dev': 87272, 'confirmation': 85129}
MINIMUM = 150
QUOTA = {'causal': 96, 'option': 16}


def exclusions():
    need(sha(SUITE) == REQUEST_DIGEST, 'Changed exclusion list')
    previous = load_tasks(DEV)
    groups = {t['legacy']['group'] for t in previous}
    earlier = read(SUITE)
    need(len(earlier) == 464 and all(t['prompt'].endswith(SUFFIX) for t in earlier), 'Unexpected requests')
    texts = [r['prompt'].removesuffix(SUFFIX) for r in earlier] + read(PREVIOUS)['free']
    texts.extend(t['prompt'] for t in previous)
    prompts = {normalized(p) for p in texts}
    bodies = {b for p in texts if (b := body_key(p))}
    return groups, prompts, bodies


def collect(seed):
    from .align_data import EXTERNAL

    rng = random.Random(seed)
    tok = load_tokenizer(parent())
    scorer = legacy_scorer()
    groups, prompts, bodies = exclusions()
    pool = defaultdict(list)
    candidate_groups = set()
    candidates = set()
    passages = set()
    with (DATA / 'records.jsonl').open() as stream:
        for line in stream:
            if '"dev"' not in line:
                continue
            row = json.loads(line)
            if row['split'] != 'dev':
                continue
            p = row['prompt']
            q, b = normalized(p), body_key(p)
            if q in prompts or b in bodies:
                groups.add(row['group'])
            if row['source'] not in EXTERNAL:
                pool[row['source']].append(row)
                candidate_groups.add(row['group'])
                candidates.add(q)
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
                p = row['prompt']
                q = normalized(p)
                if q in candidates:
                    prompts.add(q)
                b = body_key(p)
                if b in passages:
                    bodies.add(b)
    need(scanned == SPLITS, 'Unexpected split counts')
    selected = []
    counts = {key: Counter() for key in QUOTA}
    for source in sorted(pool):
        rng.shuffle(pool[source])
        for r in pool[source]:
            if counts['option'][source] >= QUOTA['option'] and (
                source not in SOURCES or counts['causal'][source] >= QUOTA['causal']
            ):
                break
            p = r['prompt']
            q, b = normalized(p), body_key(p)
            if r['group'] in groups or q in prompts or b in bodies:
                continue
            route = method(tok, p)
            if route not in QUOTA or (route == 'causal' and source not in SOURCES):
                continue
            if counts[route][source] >= QUOTA[route] or not eligible(r, tok, scorer):
                continue
            selected.append(r)
            counts[route][source] += 1
            groups.add(r['group'])
            prompts.add(q)
            if b:
                bodies.add(b)
    rng.shuffle(selected)
    need(
        len({r['group'] for r in selected}) == len(selected)
        and all(sum(v.values()) >= MINIMUM for v in counts.values()),
        'Insufficient groups',
    )
    return selected, dict(items=len(selected), counts=counts, scanned=scanned)
