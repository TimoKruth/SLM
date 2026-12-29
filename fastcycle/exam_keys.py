"""Generate once on the CPU and keep the answer key separate from prediction."""

import json
import os
import re
import secrets
from collections import Counter, defaultdict

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import extract, normalized, number
from screening.prepare import DATA, need, original_inputs, verify_inputs

from .challenge import generate

EXAM = ROOT / 'runs/challenge-2026-12-29'
SUITE = EXAM / 'requests.json'
KEY = EXAM / 'sealed/key.json'
PROTOCOL = ROOT / 'reports/transfer-2026-12-29/PROTOCOL.md'


def check_overlap(requests):
    prompts = set()
    for task in requests:
        body = task['prompt'].rsplit('\n\n', 1)[0]
        prompts.update(normalized(text) for text in (task['prompt'], body, body.split('\nA. ')[0]))
    counts = Counter()
    for filename in ['records.jsonl', 'confirmation.jsonl']:
        with (DATA / filename).open() as stream:
            for line in stream:
                row = json.loads(line)
                need(normalized(row['prompt']) not in prompts, 'Fresh47 overlap')
                counts[row['split']] += 1
    need(counts['train'] == 2343583 and counts['confirmation'] and counts['dev'], 'Partition drift')
    return counts


def seal():
    os.umask(0o077)
    verify_inputs(original_inputs())
    EXAM.mkdir(mode=0o700)
    KEY.parent.mkdir(mode=0o700)
    seed = secrets.token_hex(32)
    requests, keys = generate(seed)
    write(KEY, dict(seed=seed, answers=keys))
    write(SUITE, requests)
    info = dict(
        scanned=check_overlap(requests),
        requests=sha(SUITE),
        key=sha(KEY),
        protocol=sha(PROTOCOL),
        generator=sha(ROOT / 'fastcycle/challenge.py'),
        scorer=sha(__file__),
    )
    write(EXAM / 'seal.json', info)
    print(json.dumps(info))


def grade(key, text, cutoff=False):
    answer = extract(text)
    if cutoff or not answer:
        return False
    value = normalized(answer)
    target = normalized(key['value'])
    if key['choices']:
        idx = key['choices'].index(key['value'])
        letter = 'abcd'[idx]
        return value == target or bool(
            re.fullmatch(letter + r'(?:[.)](?:\s*' + re.escape(target) + r')?)?', value)
        )
    if number(target) is not None:
        return number(value) == number(target)
    return value == target


def metrics(keys, hits):
    groups = defaultdict(list)
    families = defaultdict(Counter)
    for k, hit in zip(keys, hits, strict=True):
        groups[k['group']].append(hit)
        families[k['family']].update(items=1, correct=int(hit))
    for group, values in groups.items():
        need(len(values) == 2, 'Incomplete group')
        families[group.rsplit('-', 1)[0]].update(pairs=1, both=int(all(values)))
    return dict(correct=sum(hits), both=sum(all(v) for v in groups.values()), by_family=families)


def interval(keys, base, hits):
    delta = defaultdict(Counter)
    for k, b, h in zip(keys, base, hits, strict=True):
        delta[k['family']][k['group']] += int(h) - int(b)
    rng = np.random.default_rng(20261230)
    total = np.zeros(10000)
    for family in sorted(delta):
        values = list(delta[family].values())
        total += rng.choice(values, (len(total), len(values))).sum(axis=1)
    return np.round(np.percentile(total * 100 / len(keys), [2.5, 97.5]), 2).tolist()


if __name__ == '__main__':
    seal()
