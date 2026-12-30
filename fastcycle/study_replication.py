"""Audit four sealed SLM passes. The answer key stays closed until reference runs finish."""

import json
from collections import Counter

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import study_joint_eval as joint
from .joint_inference import validate
from .option_inference import select
from .options import encode_options, parse_options
from .replication_panel import PANEL, SUFFIX, SUITE, verify_seal
from .run import audit

TRAIN = joint.TRAIN
WEIGHTS = joint.WEIGHTS
ARMS = ['original', 'likelihood', 'direct', 'routed']
RECIPE = dict(
    seconds=900,
    phases=['replication'],
    arms=ARMS,
    task_seconds=240,
    output=256,
    training=joint.RECIPE['training'],
    seal='391029d56fcf676134a5f638a626943f66a277b1e621cf47f6769454835553ed',
)


def worker(phase):
    return 'fastcycle.replication_worker'


def inputs(run):
    result = [
        ROOT / 'fastcycle' / (n + '.py')
        for n in (
            'study_joint',
            'study_joint_eval',
            'replication_panel',
            'replication_worker',
            'replication_report',
            'replication_reference',
            'exam_reference',
            'joint_inference',
            'reader_inference',
            'option_inference',
            'evidence',
            'study_exam',
            'study_grounding',
            'study_grounding_eval',
            'study_reader_eval',
            'grounding_data',
        )
    ]
    return (
        result
        + joint.training.inputs(TRAIN)
        + [
            SUITE,
            PANEL / 'seal.json',
            TRAIN / 'plan.json',
            TRAIN / 'status.json',
            TRAIN / 'authorization.json',
            TRAIN / 'performance/joint/timings.json',
            TRAIN / 'model/steps.jsonl',
            TRAIN / 'model/trained.json',
            WEIGHTS,
            ROOT / 'tools/diagnose_reference_pilot.py',
        ]
    )


def prepare(run):
    seal = verify_seal(RECIPE['seal'])
    trained = audit(joint.training, TRAIN, RECIPE['training'])
    return dict(
        items=seal['coverage']['items'],
        requests=seal['requests'],
        weights=trained['training']['weights'],
        original=joint.training.RECIPE['parent'],
    )


def predictions(run):
    tok = load_tokenizer(joint.training.parent())
    questions = [t['prompt'].removesuffix(SUFFIX) for t in read(SUITE)]
    journals = read(run / 'journals.json')
    outputs = {}
    for arm in ARMS:
        path = run / (arm + '.jsonl')
        need(
            sha(path) == journals[arm]['sha256'] and journals[arm]['count'] == len(questions), 'Journal drift'
        )
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        for i, (prompt, row) in enumerate(zip(questions, rows, strict=True)):
            need(
                row['index'] == i and 0 <= row['seconds'] < RECIPE['task_seconds'], 'Invalid timing or order'
            )
            if arm == 'likelihood':
                p = parse_options(prompt)
                if encode_options(tok, p):
                    idx = select(row['scores'], len(p.answers), 'likelihood')
                    need(
                        row['method'] == row['stop_reason'] == 'likelihood'
                        and row['generated'] == p.answers[idx]
                        and len(tok.encode(row['generated']).ids) == row['generated_tokens'] <= 256,
                        'Likelihood decision drift',
                    )
                else:
                    need(row == outputs['original'][i], 'Parent fallback drift')
            else:
                validate(tok, prompt, row, RECIPE['output'], arm == 'routed')
                if arm == 'routed' and row['method'] == 'causal':
                    need(row == outputs['direct'][i], 'Joint fallback drift')
        outputs[arm] = rows
    return outputs


def report(run, plan, timings):
    verify_seal(RECIPE['seal'])
    raw = predictions(run)
    return dict(
        coverage=plan['coverage'],
        journals=read(run / 'journals.json'),
        methods={arm: Counter(r['method'] for r in rows) for arm, rows in raw.items()},
    )
