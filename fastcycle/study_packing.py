"""One exact-token engineering comparison on synthetic prompts only."""

import json
import math
from statistics import median

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import cpu_reserve
from . import study_scale as source
from .author_data import Request
from .study_day import END
from .study_readout import prompt

RUN = ROOT / 'runs/packing-2026-12-31'
REPORTS = ROOT / 'reports/packing-2026-12-31'
ARMS = source.ARMS
METHODS = ['current', 'packed']
RECIPE = dict(
    phases=['packing'],
    device='cpu',
    seconds=1200,
    cutoff=END,
    batches=13,
    steps=16,
    group=4,
    base=source.RECIPE['base'],
)


def worker(phase):
    return 'fastcycle.packing_worker'


def weights(name):
    need(name in ARMS, 'Unknown readout')
    return source.RUN / name / 'adapter.safetensors'


def inputs(run):
    return source.inputs(source.RUN) + [
        source.RUN / 'plan.json',
        source.REPORTS / 'aggregate.json',
        REPORTS / 'PROTOCOL.md',
        *(
            ROOT / 'fastcycle' / f'{k}.py'
            for k in ('study_scale', 'packed_prefix', 'packing_worker', 'packing_launch')
        ),
        *(weights(n) for n in ARMS),
    ]


def requests(j):
    need(0 <= j < 13, 'Invalid batch')

    def item(i):
        detail = ' in the blue rack' * (i % 3)
        return f'Which numbered object follows tile {i} on shelf {i % 7}{detail}?'

    return [Request('AB'[i % 2], item(i), item(209 - i)) for i in range(j * 8, j * 8 + 8)]


def prepare(run):
    data = read(source.REPORTS / 'aggregate.json')
    need(
        run == RUN
        and sha(source.RUN / 'plan.json') == data['plan_sha256']
        and all(sha(weights(n)) == data['training'][n]['weights'] for n in ARMS),
        'Changed readout',
    )
    tok = load_tokenizer(source.parent())
    questions = [q.text() for j in range(13) for q in requests(j)]
    lengths = [len(prompt(tok, q)) for q in questions]
    need(len(set(questions)) == 104 and max(lengths) + 16 <= 1024, 'Bad test set')
    return dict(batches=13, heads=24, rows=8, steps=16, group=4, minimum=min(lengths), maximum=max(lengths))


def counts(outputs, names, batch, steps, group):
    """The first prediction uses prompt states. A stop requires no subsequent forward."""
    current = batch * sum(min(steps - 1, max(map(len, outputs[n]))) for n in names)
    packed = 0
    for start in range(0, len(names), group):
        chunk = names[start : start + group]
        packed += sum(
            len({(r, tuple(seq[:t])) for n in chunk for r, seq in enumerate(outputs[n]) if len(seq) >= t})
            for t in range(1, steps)
        )
    return dict(current=current, packed=packed)


def aggregate(rows):
    need(len(rows) == 13, 'Incomplete timing')
    measured = rows[1:]
    seconds = {k: sum(r['seconds'][k] for r in measured) for k in METHODS}
    peaks = {k: max(r['peak_bytes'][k] for r in rows) for k in METHODS}
    ratios = [r['seconds']['current'] / r['seconds']['packed'] for r in measured]
    ratio = seconds['current'] / seconds['packed']
    wins = sum(r > 1 for r in ratios)
    return dict(
        batches=rows,
        checked=13 * 8 * 24,
        measured=12 * 8 * 24,
        seconds_by_method=seconds,
        peak_bytes=peaks,
        ratio=ratio,
        median_ratio=median(ratios),
        wins=wins,
        recommend=ratio >= 1.1 and wins >= 9 and peaks['packed'] <= 2**31,
    )


def report(run, plan, timings):
    info = read(run / 'results.json')
    path = run / 'timing.jsonl'
    need(
        sha(path) == info['journal'] and timings['packing']['observed_training_steps'] == 0,
        'Unexpected training or changed timing',
    )
    tok = load_tokenizer(source.parent())
    stops = {tok.token_to_id(t) for t in ('<eos>', '<bos>', '<pad>', '<question>')}
    rows = []
    for j, line in enumerate(path.read_bytes().splitlines()):
        r = json.loads(line)
        ids = r.pop('outputs')
        need(
            r['index'] == j
            and r['order'] == (METHODS if j == 0 or j % 2 else METHODS[::-1])
            and set(ids) == set(METHODS)
            and ids['current'] == ids['packed']
            and set(ids['current']) == set(ARMS),
            'Output mismatch',
        )
        for seqs in ids['current'].values():
            need(
                len(seqs) == 8
                and all(
                    len(seq) <= 16 and all(type(i) is int and i not in stops and 0 <= i < 16384 for i in seq)
                    for seq in seqs
                ),
                'Malformed continuation',
            )
        for k in METHODS:
            need(0 < r['seconds'][k] < math.inf and r['peak_bytes'][k] > 0, 'Bad timing')
        rows.append(dict(**r, rows=counts(ids['current'], ARMS, 8, 16, 4)))
    return dict(
        coverage=plan['coverage'],
        device=info['device'],
        battery=cpu_reserve.audit(run, info, END),
        **aggregate(rows),
    )
