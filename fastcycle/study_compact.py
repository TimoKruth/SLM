"""Measure speed, storage and answer changes from three post-training representations."""

import json
from collections import Counter

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import legacy_scorer
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import pairs, read

from . import study_joint_speed as speed
from .compact import MODES
from .study_exam import development
from .study_grounding_eval import breadth
from .study_reader_eval import baseline, reading

RECIPE = dict(seconds=900, phases=['compact'], modes=list(MODES), max_batch=8, depth=speed.RECIPE['depth'])


def worker(phase):
    return 'fastcycle.compact_worker'


def inputs(run):
    return (
        speed.inputs(run)
        + [ROOT / 'fastcycle' / (name + '.py') for name in ('compact', 'compact_worker', 'study_joint_speed')]
        + [ROOT / 'reports/overnight-2026-12-30/COMPACT.md']
    )


def prepare(run):
    return speed.prepare(run)


def weight_check(path, meta):
    need(sha(path) == meta['weights'] and path.stat().st_size == meta['bytes'], 'Changed compact weights')
    with path.open('rb') as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
        start = f.tell()
        size = 0
        for name, value in header.items():
            if name == '__metadata__':
                continue
            dtype = {'F32': '<f4', 'F16': '<f2', 'U32': '<u4'}[value['dtype']]
            a, b = value['data_offsets']
            need(
                0 <= a < b <= meta['bytes'] - start
                and b - a == int(np.prod(value['shape'])) * np.dtype(dtype).itemsize,
                'Bad weight layout',
            )
            size += b - a
            f.seek(start + a)
            need(np.isfinite(np.frombuffer(f.read(b - a), dtype=dtype)).all(), 'Nonfinite weights')
        need(start + size == meta['bytes'], 'Incomplete weight file')


def outputs(path, count, meta):
    need(sha(path) == meta['sha256'] and count == meta['count'], 'Changed predictions')
    values = []
    elapsed = 0
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        need(
            row['offset'] == len(values)
            and 0 < len(row['outputs']) <= RECIPE['max_batch']
            and 0 < row['seconds'] < RECIPE['seconds'],
            'Invalid batch',
        )
        for r in row['outputs']:
            need(
                r['method'] in ('option', 'span', 'causal')
                and type(r['limited']) is bool
                and 0 <= r['tokens'] <= 256
                and isinstance(r['text'], str),
                'Bad response',
            )
            values.append(
                dict(
                    generated=r['text'],
                    generated_tokens=r['tokens'],
                    method=r['method'],
                    stop_reason='token_limit' if r['limited'] else 'complete',
                )
            )
        elapsed += row['seconds']
    need(len(values) == count, 'Incomplete output')
    return values, elapsed


def report(run, plan, timings):
    meta = read(run / 'journals.json')
    need(set(meta) == set(MODES), 'Missing precision')
    records = {}
    for mode in MODES:
        folder = run / mode
        path = speed.serial.WEIGHTS if mode == 'fp32' else folder / 'compact.safetensors'
        weight_check(path, meta[mode])
        records[mode] = {
            k: outputs(folder / (k + '.jsonl'), v, meta[mode][k])
            for k, v in plan['coverage']['items'].items()
        }
    tok = load_tokenizer(speed.serial.training.parent())
    dev = development()
    scorer = legacy_scorer()
    items = read(baseline.TRAIN / 'pairs.json')
    keys = read(baseline.TRAIN / 'keys.json')
    metrics = {}
    hits = {}
    for mode, sections in records.items():
        broad, regular = breadth(dev, sections['breadth'][0], scorer)
        direct, free, both = reading(items, keys, sections['free'][0], tok)
        hits[mode] = dict(breadth=regular, reading=free, both=both)
        matches = {}
        for section, (rows, elapsed) in sections.items():
            base = records['fp32'][section][0]
            need(all(a['method'] == b['method'] for a, b in zip(base, rows, strict=True)), 'Routing changed')
            changes = Counter(a['method'] for a, b in zip(base, rows, strict=True) if a != b)
            matches[section] = dict(
                seconds=round(elapsed, 4), changed=changes, identical=len(rows) - sum(changes.values())
            )
        metrics[mode] = dict(breadth=broad, reading=direct, timing=matches)
    paired = {
        k: {section: pairs(hits['fp32'][section], v) for section, v in value.items()}
        for k, value in hits.items()
        if k != 'fp32'
    }
    return dict(metrics=metrics, paired=paired, journals=meta)
