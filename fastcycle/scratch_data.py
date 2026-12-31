"""Filter the immutable Fresh47 indices before a fresh causal pretraining run."""

import json
import os
import time
from collections import Counter

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import normalized
from screening.prepare import DATA, need, original_inputs, verify_inputs
from slm.data import Sampler
from tools.screen_report import read

from . import retired_external, retired_panels, retired_practice
from .adapter_panel import SPLITS
from .long_panel import grams
from .power_budget import action, sample
from .replication_panel import body_key

RUN = ROOT / 'runs/scratch197-2026-12-31'
MANIFEST = '8f737b1cd0088f73231e14a052922af716068e638db8f06de3b2853a6b864ee3'


def guard():
    need(not (RUN / 'STOP').exists(), 'Preparation stopped')
    need(action(sample(time.time())) != 'stop', 'Power guard during CPU preparation')


def records(name='records.jsonl'):
    with (DATA / name).open() as stream:
        for i, line in enumerate(stream):
            if i % 50000 == 0:
                guard()
            row = json.loads(line)
            need(row['original_split'] == 'train', 'Unexpected origin')
            yield row


def excluded(rows, retired, external, practice):
    """Scan all siblings before retaining any row, even across source boundaries."""
    groups, prompts, bodies = retired

    def questions():
        for row in rows:
            text, group = row['prompt'], row['group']
            if (
                normalized(text) in prompts
                or body_key(text) in bodies
                or not external.isdisjoint(grams(text))
                or not external.isdisjoint(grams(row['answer']))
            ):
                groups.add(group)
            yield group, text

    groups.update(practice.blocked_groups(questions()))
    return groups


def prepare():
    guard()
    verify_inputs(original_inputs())
    need(sha(DATA / 'manifest.json') == MANIFEST, 'Wrong data release')
    manifest = read(DATA / 'manifest.json')
    retired = retired_panels.exclusions()
    groups, prompts, bodies = retired
    count = 0
    for row in records('confirmation.jsonl'):
        need(row['split'] == 'confirmation', 'Bad holdout split')
        groups.add(row['group'])
        prompts.add(normalized(row['prompt']))
        if b := body_key(row['prompt']):
            bodies.add(b)
        count += 1
    need(count == SPLITS['confirmation'], 'Incomplete holdout')
    print('Scanning the full training and development frame', flush=True)
    blocked = excluded(records(), retired, retired_external.exclusions(), retired_practice.exclusions())
    counts = Counter()
    keep = {}
    for key, entry in manifest['counts'].items():
        if key.endswith(('.train', '.dev')) and entry['records']:
            keep[key] = np.zeros(entry['records'], dtype=bool)
    for row in records():
        key = row['source'] + '.' + row['split']
        keep[key][counts[key]] = row['group'] not in blocked
        counts[key] += 1
    need(all(counts[k] == len(mask) for k, mask in keep.items()), 'Incomplete index alignment')
    coverage = {}
    for split in ('train', 'dev'):
        names = {k.split('.')[0]: int(mask.sum()) for k, mask in keep.items() if k.endswith('.' + split)}
        need(sum(n for k, n in counts.items() if k.endswith('.' + split)) == SPLITS[split], 'Split mismatch')
        if split == 'train':
            need(len(names) == 47 and min(names.values()) > 0, 'Lost a training source')
        coverage[split] = dict(
            records=sum(names.values()), by_source=names, sources=sum(v > 0 for v in names.values())
        )
    guard()
    with (RUN / 'keep.npz').open('xb') as f:
        np.savez(f, **keep)
    write(RUN / 'coverage.json', coverage)
    print(coverage, flush=True)


def sampler(run, split, seed):
    coverage = read(run / 'coverage.json')[split]['by_source']
    weights = read(DATA / 'manifest.json')['source_weights' if split == 'train' else 'evaluation_weights']
    selected = {k: w for k, w in weights.items() if coverage[k]}
    result = Sampler(DATA, split, seed, 1024, weights=selected)
    with np.load(run / 'keep.npz', allow_pickle=False) as masks:
        for name in selected:
            mask = masks[name + '.' + split]
            index = result.indices[name]
            need(
                mask.dtype == bool and mask.shape == (len(index),) and mask.sum() == coverage[name],
                'Bad mask',
            )
            result.indices[name] = index[mask]
    return result


if __name__ == '__main__':
    os.umask(0o077)
    RUN.mkdir(mode=0o700)
    prepare()
