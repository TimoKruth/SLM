"""One speed and equivalence pass on all 1,469 development prompts in batches of eight."""

import json
from collections import Counter

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from screening.prepare import need
from tools.screen_report import read

from . import study_joint_eval as serial

EVAL = ROOT / 'runs/joint-eval-2026-12-30'
EVIDENCE = ROOT / 'reports/overnight-2026-12-30/joint.json'
RECIPE = dict(seconds=360, phases=['joint_speed'], max_batch=8, depth=serial.RECIPE['depth'])


def worker(phase):
    return 'fastcycle.joint_speed_worker'


def inputs(run):
    result = [
        ROOT / 'fastcycle' / (name + '.py')
        for name in ('joint_batch', 'joint_speed_worker', 'study_joint_eval')
    ]
    return (
        result
        + serial.inputs(EVAL)
        + [
            EVIDENCE,
            EVAL / 'plan.json',
            EVAL / 'status.json',
            EVAL / 'journals.json',
            EVAL / 'free.jsonl',
            EVAL / 'breadth.jsonl',
        ]
    )


def prepare(run):
    evidence = read(EVIDENCE)
    need(
        sha(EVAL / 'plan.json') == evidence['plan_sha256']
        and read(EVAL / 'status.json')['status'] == 'completed'
        and sha(serial.WEIGHTS) == evidence['training']['training']['weights'],
        'Wrong serial evaluation',
    )
    for section, meta in evidence['journals'].items():
        need(sha(EVAL / (section + '.jsonl')) == meta['sha256'], 'Changed serial outputs')
    return dict(items={k: v['count'] for k, v in evidence['journals'].items()}, weights=sha(serial.WEIGHTS))


def compare(expected, result):
    return (
        expected['generated'] == result['text']
        and expected['method'] == result['method']
        and expected['generated_tokens'] == result['tokens']
        and (expected['stop_reason'] == 'token_limit') == result['limited']
    )


def report(run, plan, timings):
    meta = read(run / 'journals.json')
    sections = {}
    for section, count in plan['coverage']['items'].items():
        path = run / (section + '.jsonl')
        need(sha(path) == meta[section]['sha256'], 'Journal drift')
        original = [json.loads(line)['routed'] for line in (EVAL / path.name).read_bytes().splitlines()]
        batches = [json.loads(line) for line in path.read_bytes().splitlines()]
        result = []
        for row in batches:
            need(
                row['offset'] == len(result)
                and 0 < row['seconds'] < RECIPE['seconds']
                and 0 < len(row['outputs']) <= RECIPE['max_batch'],
                'Malformed batch',
            )
            result.extend(row['outputs'])
        need(len(result) == len(original) == count, 'Incomplete timing')
        differences = Counter(x['method'] for x, y in zip(original, result, strict=True) if not compare(x, y))
        elapsed = sum(row['seconds'] for row in batches)
        baseline = sum(row['seconds'] for row in original)
        sections[section] = dict(
            items=count,
            matches=count - sum(differences.values()),
            differences=differences,
            batched_seconds=round(elapsed, 4),
            prior_serial_seconds=round(baseline, 4),
            observed_ratio=round(baseline / elapsed, 3),
            items_per_second=round(count / elapsed, 3),
        )
    return dict(sections=sections, journals=meta)
