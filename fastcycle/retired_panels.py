"""Resolve retired December groups from request text without opening answer journals."""

import json

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import normalized
from screening.prepare import DATA, need
from tools.screen_report import read

from .adapter_panel import SPLITS
from .evening_panel import retired
from .learning_data import exclusions as external_stems
from .long_panel import grams
from .replication_panel import body_key

REQUESTS = ROOT / 'runs/evening-2026-12-30/requests.json'
DIGEST = '5b3586e093b8b55f2b41ade584c6b2503bef45eb4cf68d4fd20d2e1802b42c0b'


def development_rows(path):
    with path.open() as stream:
        for line in stream:
            if '"dev"' in line:
                row = json.loads(line)
                if row['split'] == 'dev':
                    yield row['group'], row['prompt']


def resolve(previous, requests, rows, blocked, expected):
    groups, prompts, bodies = map(set, previous)
    additional = set(map(normalized, requests))
    need(len(additional) == len(requests) and additional.isdisjoint(prompts), 'Repeated retired prompt')
    prompts.update(additional)
    for prompt in requests:
        if body := body_key(prompt):
            need(body not in bodies, 'Repeated retired passage')
            bodies.add(body)
    unresolved = additional.copy()
    count = 0
    for group, prompt in rows:
        count += 1
        key = normalized(prompt)
        unresolved.discard(key)
        if key in prompts or body_key(prompt) in bodies or not blocked.isdisjoint(grams(prompt)):
            groups.add(group)
    need(count == expected and not unresolved, 'Incomplete development exclusion scan')
    return groups, prompts, bodies


def exclusions():
    """For future draws, reject matching groups, normalized prompts and passage bodies."""
    need(sha(REQUESTS) == DIGEST, 'Changed retired list')
    prompts = read(REQUESTS)
    need(len(prompts) == 997 and all(isinstance(p, str) and p.strip() for p in prompts), 'Bad request format')
    return resolve(
        retired(), prompts, development_rows(DATA / 'records.jsonl'), external_stems(), SPLITS['dev']
    )


if __name__ == '__main__':
    groups, prompts, bodies = exclusions()
    print(f'Excluded {len(groups)} groups, {len(prompts)} prompts and {len(bodies)} passage bodies')
