"""Freeze models before the draw, then audit four SLM policies without the key."""

import json
import secrets
import sys
from collections import Counter
from types import SimpleNamespace

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import gap
from .adapter import support
from .candidate_model import decision
from .evidence import SOURCES, Evidence, files, records
from .gap_panel import BLIND, collect
from .joint_inference import validate
from .options import encode_options, parse_options
from .replication_panel import PREVIOUS, SUFFIX, SUITE, requests
from .run import inputs as freeze
from .study_candidates import winner
from .study_composition import REPORTS, adapter
from .study_joint import parent

PANEL = ROOT / 'runs/replication-gap-2026-12-30'
SLM = ROOT / 'runs/slm-gap-2026-12-30'
CANDIDATES = ROOT / 'runs/candidates-gap-2026-12-30'
SHORT = adapter('short')
CHOICE = gap.REPORTS / 'candidates.json'
ARMS = ['base', 'primary', 'gate', 'assisted']
RECIPE = dict(
    seconds=900,
    phases=['panel'],
    arms=ARMS,
    limit=256,
    task_seconds=240,
    policies=dict(primary='base', gate='curriculum_gate', assisted='primary+support'),
)
HEADS = [CANDIDATES / f'curriculum-{seed}.safetensors' for seed in gap.SEEDS]


def worker(phase):
    return 'fastcycle.gap_worker'


def fixed(run):
    return gap.common(
        [
            'gap_panel',
            'gap_worker',
            'gap_reference',
            'gap_report',
            'adapter_panel',
            'study_fallback',
            'study_composition',
            'study_compact',
            'study_candidates',
            'candidate_model',
            'route_adapter',
            'replication_panel',
            'replication_reference',
            'exam_reference',
            'replication_report',
            'study_replication',
            'study_blind',
        ]
    ) + [
        BLIND,
        PREVIOUS,
        SUITE,
        SHORT,
        CHOICE,
        REPORTS / 'fallback.json',
        *HEADS,
        *(p for s in SOURCES for p in files(s)),
    ]


def inputs(run):
    return fixed(run) + [run / 'requests.json', run / 'freeze.json']


def prepare(run):
    gap.baseline()
    study = read(CHOICE)
    need(winner(study['metrics']) == study['selected'] == 'base', 'Unexpected selection')
    need(sha(SHORT) == read(REPORTS / 'fallback.json')['training']['weights'], 'Short adapter drift')
    for path in HEADS:
        need(sha(path) == study['training']['fits'][path.stem]['weights'], 'Changed verifier')
    lock = freeze(SimpleNamespace(__file__=__file__, inputs=fixed), run)
    write(run / 'freeze.json', lock)
    seed = secrets.token_hex(32)
    rows, draw = collect(seed)
    (run / 'sealed').mkdir(mode=0o700)
    key = run / 'sealed/records.json'
    write(key, dict(seed=seed, records=rows))
    write(run / 'requests.json', requests(rows))
    need(lock == frozen(freeze(sys.modules[__name__], run), run), 'Drift during draw')
    return dict(
        draw=draw,
        key=sha(key),
        short=sha(SHORT),
        heads=[sha(p) for p in HEADS],
        base=gap.BASE,
        requests=sha(run / 'requests.json'),
    )


def frozen(inputs, run):
    return {
        k: v for k, v in inputs.items() if k not in {str(run / 'requests.json'), str(run / 'freeze.json')}
    }


def lookup(tok):
    return Evidence(*(records(tok, s) for s in SOURCES))


def close(raw):
    a, b = sorted(raw, reverse=True)[:2]
    return a - b < 0.8


def rerank(scores, logits):
    base = np.array(scores, dtype=np.float32).mean(axis=0, keepdims=True)
    values = np.asarray(logits, dtype=np.float32)
    need(values.shape == (2, base.shape[1]) and np.isfinite(values).all(), 'Invalid verifier')
    return int(decision(values.mean(axis=0, keepdims=True), base, True)[0])


def predictions(run):
    tok = load_tokenizer(parent())
    evidence = lookup(tok)
    questions = read(run / 'requests.json')
    meta = read(run / 'journal.json')
    path = run / 'answers.jsonl'
    need(sha(path) == meta['sha256'] and len(questions) == meta['items'], 'Changed outputs')
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    result = {k: [] for k in ARMS}
    counts = Counter()
    for i, (r, q) in enumerate(zip(rows, questions, strict=True)):
        p = q['prompt'].removesuffix(SUFFIX)
        need(
            q['id'] == str(i) == str(r['index']) and p + SUFFIX == q['prompt'] and q['kind'] == 'external',
            'Order drift',
        )
        base = r['base']
        primary = r['primary']
        validate(tok, p, base, 256, True)
        validate(tok, p, primary, 256, True)
        if base['method'] != 'causal':
            need(base == primary, 'Changed fixed route')
        gate = r['gate']
        assist = r['assisted']
        if base['method'] == 'option' and close(np.mean(np.array(base['scores'], dtype=np.float32), axis=0)):
            parsed = parse_options(p)
            chosen = rerank(base['scores'], r['verifier'])
            need(gate['generated'] == parsed.answers[chosen], 'Rerank drift')
            counts.update(
                close=1,
                extra_encodings=len(encode_options(tok, parsed).options),
                switched=int(gate['generated'] != base['generated']),
            )
        else:
            need(gate == primary and r['verifier'] is None, 'Invalid intervention')
        extra = support(p, evidence) if primary['method'] != 'option' else None
        if extra and len(tok.encode(extra[1]).ids) <= 256 and extra[1].strip():
            need(assist['method'] == extra[0] and assist['generated'] == extra[1], 'Incorrect assistance')
            counts[extra[0]] += 1
        else:
            need(assist == primary, 'Unexpected assistance')
        for k in ARMS:
            row = r[k]
            need(0 <= row['seconds'] < 240 and 0 <= row['generated_tokens'] <= 256, 'Invalid budget')
            if k in ('gate', 'assisted') and row != primary:
                need(
                    row['generated_tokens'] == len(tok.encode(row['generated']).ids)
                    and row['stop_reason'] == row['method'],
                    'Invalid replacement',
                )
            result[k].append(row)
    return result, counts


def report(run, plan, timings):
    gap.validate_run(run, plan)
    need(frozen(plan['inputs'], run) == read(run / 'freeze.json'), 'Invalid freeze')
    outputs, counts = predictions(run)
    return dict(
        coverage=plan['coverage'],
        journal=read(run / 'journal.json'),
        interventions=counts,
        methods={k: Counter(r['method'] for r in v) for k, v in outputs.items()},
    )
