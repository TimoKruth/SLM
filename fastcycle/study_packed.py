"""Audit throughput and equivalence in forward and reverse schedule order."""

import json
from collections import Counter

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from screening.prepare import need
from tools.screen_report import read

from . import study_joint_speed as speed
from .packed import WINDOW

ARMS = ['arrival', 'grouped', 'release']
RECIPE = dict(
    seconds=600, phases=['packed'], order=ARMS + ARMS[::-1], window=WINDOW, depth=speed.RECIPE['depth']
)


def worker(phase):
    return 'fastcycle.packed_worker'


def inputs(run):
    return speed.inputs(run) + [
        ROOT / 'fastcycle/study_joint_speed.py',
        ROOT / 'fastcycle/packed.py',
        ROOT / 'fastcycle/packed_worker.py',
        ROOT / 'fastcycle/supervised.py',
        ROOT / 'fastcycle/campaign.py',
        ROOT / 'reports/overnight-2026-12-30/PACKED.md',
    ]


def prepare(run):
    return speed.prepare(run)


def validated(rows, schedule, expected):
    offset = 0
    elapsed = 0
    differences = Counter()
    for window in rows:
        stop = min(offset + WINDOW, len(expected))
        need(
            window['offset'] == offset
            and window['schedule'] == schedule
            and 0 < window['seconds'] < RECIPE['seconds']
            and len(window['outputs']) == stop - offset > 0,
            'Invalid schedule window',
        )
        for before, after in zip(expected[offset:stop], window['outputs'], strict=True):
            need(
                type(after['limited']) is bool
                and type(after['tokens']) is int
                and 0 <= after['tokens'] <= 256
                and isinstance(after['text'], str)
                and after['method'] in ('causal', 'option', 'span'),
                'Invalid output',
            )
            if not speed.compare(before, after):
                differences[before['method']] += 1
        elapsed += window['seconds']
        offset = stop
    need(offset == len(expected), 'Incomplete pass')
    return elapsed, differences


def report(run, plan, timings):
    journals = read(run / 'journals.json')
    sections = {}
    count = plan['coverage']['items']
    need(
        set(journals) == {f'{i}-{s}' for i in range(len(RECIPE['order'])) for s in count}, 'Missing journals'
    )
    for section, n in count.items():
        path = speed.EVAL / (section + '.jsonl')
        expected = [json.loads(line)['routed'] for line in path.read_bytes().splitlines()]
        need(len(expected) == n, 'Reference count')
        results = {arm: dict(seconds=[], differences=Counter()) for arm in ARMS}
        for i, arm in enumerate(RECIPE['order']):
            name = f'{i}-{section}'
            path = run / (name + '.jsonl')
            need(sha(path) == journals[name], 'Journal drift')
            elapsed, differences = validated(
                (json.loads(line) for line in path.read_bytes().splitlines()), arm, expected
            )
            results[arm]['seconds'].append(round(elapsed, 6))
            results[arm]['differences'].update(differences)
        for record in results.values():
            total = sum(record['seconds'])
            record.update(
                checked=n * 2,
                matches=n * 2 - sum(record['differences'].values()),
                items_per_second=round(2 * n / total, 3),
                speedup=round(sum(results['arrival']['seconds']) / total, 3),
            )
        sections[section] = results
    return dict(order=RECIPE['order'], sections=sections, journals=journals)
