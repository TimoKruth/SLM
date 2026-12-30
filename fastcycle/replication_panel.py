"""One private, group-disjoint internal replication panel from unused development records."""

import json
import os
import random
import secrets
from collections import Counter, defaultdict

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import legacy_scorer, load_tasks, normalized
from screening.policy import score
from screening.prepare import DATA, DEV, need, original_inputs, verify_inputs
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from .align_data import EXTERNAL
from .option_inference import parent_inputs
from .options import encode_options, parse_options
from .span_data import parse
from .study_transfer import parent

PANEL = ROOT / 'runs/replication-2026-12-30'
SUITE = PANEL / 'requests.json'
KEY = PANEL / 'sealed/records.json'
PROTOCOL = ROOT / 'reports/overnight-2026-12-30/REPLICATION.md'
PREVIOUS = ROOT / 'runs/grounding-eval-2026-12-29/generation.json'
SUFFIX = '\n\nGive only the final answer on one line, without explanation. For displayed options, give the option letter or the exact option text.'
QUOTA = 16


def body_key(prompt):
    parts = parse(prompt)
    return normalized(parts[1]) if parts else None


def task(row):
    return dict(
        id=str(row['original_id']),
        source=row['source'],
        kind='legacy_proxy',
        prompt=row['prompt'],
        reference=row['answer'],
        legacy=row,
    )


def eligible(row, tok, scorer):
    p = row['prompt']
    if SUFFIX in p or not p.strip() or row['original_split'] != 'train':
        return False
    if len(tok.encode('<bos><question>\n' + p + SUFFIX + '\n<answer>\n').ids) > 768:
        return False
    try:
        # Validate layout and reference parseability. No model predictions are used.
        score(task(row), 'original', dict(text='placeholder', tokens=1, stop='special_token'), scorer)
        parsed = parse_options(p)
        if encode_options(tok, parsed):
            parent_inputs(tok, p, parsed)
            if any(len(tok.encode(t).ids) > 256 for t in parsed.answers):
                return False
    except (ValueError, IndexError):
        return False
    return True


def collect(seed):
    rng = random.Random(seed)
    tok = load_tokenizer(parent())
    scorer = legacy_scorer()
    previous = load_tasks(DEV)
    groups = {t['legacy']['group'] for t in previous}
    prompts = {normalized(t['prompt']) for t in previous}
    paired = set(read(PREVIOUS)['free'])
    bodies = {b for p in paired | {t['prompt'] for t in previous} if (b := body_key(p))}
    prompts.update(map(normalized, paired))
    pool = defaultdict(list)
    scanned = Counter()
    # Keep only candidate strings in memory. A second streaming pass removes
    # collisions regardless of where training records appear in the file.
    with (DATA / 'records.jsonl').open() as stream:
        for line in stream:
            if '"dev"' not in line:
                continue
            row = json.loads(line)
            if row['split'] != 'dev':
                continue
            if row['prompt'] in paired:
                groups.add(row['group'])
            if row['source'] not in EXTERNAL:
                pool[row['source']].append(row)
    candidates = [r for records in pool.values() for r in records]
    candidate_groups = {r['group'] for r in candidates}
    candidate_prompts = {normalized(r['prompt']) for r in candidates}
    candidate_bodies = {b for r in candidates if (b := body_key(r['prompt']))}
    for name in ('records.jsonl', 'confirmation.jsonl'):
        with (DATA / name).open() as stream:
            for line in stream:
                row = json.loads(line)
                scanned[row['split']] += 1
                if row['split'] == 'dev':
                    continue
                if row['group'] in candidate_groups:
                    groups.add(row['group'])
                q = normalized(row['prompt'])
                if q in candidate_prompts:
                    prompts.add(q)
                body = body_key(row['prompt'])
                if body in candidate_bodies:
                    bodies.add(body)
    need(scanned['train'] == 2343583 and scanned['confirmation'] and scanned['dev'], 'Split drift')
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
    return selected, dict(scanned=scanned, by_source=counts, items=len(selected), sources=len(counts))


def requests(records):
    return [
        dict(id=str(i), source='internal', kind='external', prompt=r['prompt'] + SUFFIX)
        for i, r in enumerate(records)
    ]


def verify_seal(digest):
    need(sha(PANEL / 'seal.json') == digest, 'Seal changed')
    seal = read(PANEL / 'seal.json')
    need(
        seal['requests'] == sha(SUITE)
        and seal['key'] == sha(KEY)
        and seal['protocol'] == sha(PROTOCOL)
        and seal['sampler'] == sha(__file__)
        and seal['previous'] == sha(PREVIOUS),
        'Panel drift',
    )
    items = load_tasks(SUITE)
    need(
        len(items) == seal['coverage']['items']
        and all(
            t['id'] == str(i) and t['kind'] == 'external' and t['prompt'].endswith(SUFFIX)
            for i, t in enumerate(items)
        ),
        'Request mismatch',
    )
    return seal


def seal():
    os.umask(0o077)
    verify_inputs(original_inputs())
    PANEL.mkdir(mode=0o700)
    KEY.parent.mkdir(mode=0o700)
    seed = secrets.token_hex(32)
    rows, coverage = collect(seed)
    need(len(rows) >= 300 and len({r['group'] for r in rows}) == len(rows), 'Inadequate panel')
    write(KEY, dict(seed=seed, records=rows))
    write(SUITE, requests(rows))
    write(
        PANEL / 'seal.json',
        dict(
            coverage=coverage,
            requests=sha(SUITE),
            key=sha(KEY),
            protocol=sha(PROTOCOL),
            sampler=sha(__file__),
            previous=sha(PREVIOUS),
        ),
    )
    digest = sha(PANEL / 'seal.json')
    verify_seal(digest)
    print(json.dumps(dict(digest=digest, coverage=coverage)))


if __name__ == '__main__':
    seal()
