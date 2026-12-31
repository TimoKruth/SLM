"""Frozen causal readout experiment on the two complementary factual cohorts."""

import json
import math
from collections import Counter

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import legacy_scorer, normalized
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import check_weights, read

from . import cpu_reserve
from . import study_binding as binding
from .study_acquisition import FACTS, combine, data, half, hits, questions
from .study_binding import SEEDS, batches, breadth, outputs, parent, prior
from .study_blind import delta
from .study_day import END

RUN = ROOT / 'runs/readout-2026-12-31'
REPORTS = ROOT / 'reports/readout-2026-12-31'
KINDS = ['local', 'persistent']
ARMS = [
    f'{kind}-{fold}{i}'
    for i in '12'
    for fold in ('ab' if i == '1' else 'ba')
    for kind in (KINDS if i == '1' else reversed(KINDS))
]
TOTAL = data.STEPS * len(ARMS)
RECIPE = dict(
    arms=ARMS,
    phases=['readout'],
    seconds=2400,
    cutoff=END,
    device='cpu',
    seeds=SEEDS,
    facts=binding.RECIPE['facts'],
    base=binding.RECIPE['base'],
    parameters=712704,
    peak=0.003,
    updates=data.STEPS,
)


def worker(phase):
    return 'fastcycle.readout_worker'


def inputs(run):
    return binding.inputs(run) + [
        REPORTS / 'PROTOCOL.md',
        ROOT / 'reports/binding-cpu-2026-12-31/PROTOCOL.md',
        *(
            ROOT / 'fastcycle' / f'{k}.py'
            for k in (
                'study_binding',
                'study_day',
                'cpu_reserve',
                'prompt_readout',
                'readout_launch',
                'readout_worker',
            )
        ),
    ]


def spec(name):
    need(name in ARMS, 'Invalid readout fit')
    return SEEDS[int(name[-1]) - 1], name[-2], name.startswith('persistent-')


def rate(i):
    return RECIPE['peak'] * binding.rate(i) / binding.RECIPE['peak']


def prompt(tok, q):
    return tok.encode('<bos><question>\n' + q + '\n<answer>\n').ids


def layout(tok, rows):
    """Derive prompt-only pooling masks and compact teacher-forcing positions from the actual labels."""
    x, y = batches.training_frames(data.pack(tok, rows, False))
    ids = x.reshape(-1, x.shape[-1])
    masks = y.reshape(ids.shape)
    qs = [prompt(tok, data.frames(row, False)[j]) for j in range(4) for row in rows]
    return compact(ids, masks, qs)


def compact(ids, masks, qs):
    need(ids.shape == masks.shape and len(ids) == len(qs) and np.isin(masks, [0, 1]).all(), 'Invalid masks')
    width = int(masks.sum(axis=1).max())
    positions = np.zeros((len(ids), width), dtype=np.int32)
    weights = np.zeros(positions.shape, dtype=np.float32)
    labels = np.zeros_like(positions)
    pooled = np.zeros_like(ids[:, :-1], dtype=bool)
    for i, (seq, mask, q) in enumerate(zip(ids, masks, qs, strict=True)):
        start = len(q)
        idx = np.flatnonzero(mask)
        n = len(idx)
        need(
            start > 0
            and n > 0
            and np.array_equal(seq[:start], q)
            and np.all(seq[:start] > 0)
            and np.array_equal(idx, np.arange(start, start + n))
            and np.all(seq[idx] > 0),
            'Prompt or label boundary drift',
        )
        pooled[i, :start] = True
        positions[i, :n] = idx - 1
        labels[i, :n] = seq[idx]
        weights[i, :n] = 1 / n
    return ids[:, :-1], pooled, positions, labels, weights


def prepare(run):
    need(run == RUN and sha(FACTS) == RECIPE['facts'], 'Wrong run or cohort')
    rows = read(FACTS)
    tok = load_tokenizer(parent())
    counts = {}
    for fold in 'ab':
        sample = half(rows, fold)
        packed = layout(tok, sample)
        counts[fold] = dict(
            rows=len(packed[0]), width=packed[-1].shape[1], targets=int(np.count_nonzero(packed[-1]))
        )
    prompts = questions(rows) + [t['prompt'] for t, _ in prior.fact_dev()[1]]
    need(len(prompts) == 798 and max(len(prompt(tok, q)) for q in prompts) <= 768, 'Prompt inventory')
    return dict(halves=counts, updates=TOTAL, probe=768, development=30)


def trace(folder, result, rows, packed):
    seed, _, _ = spec(folder.name)
    path = folder / 'adapter.safetensors'
    log = folder / 'steps.jsonl'
    need(sha(path) == result['weights'] and sha(log) == result['steps'], 'Changed readout')
    check_weights(path)
    with path.open('rb') as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
    need(
        {k: v['shape'] for k, v in header.items() if k != '__metadata__'}
        == dict(left=[768, 464], right=[464, 768]),
        'Changed readout dimensions',
    )
    sec = 0
    tokens = targets = 0
    for i, (line, (frame, idx)) in enumerate(
        zip(log.read_bytes().splitlines(), batches.schedule(rows, seed, False), strict=True), 1
    ):
        r = json.loads(line)
        slots = np.array(idx) + frame * data.SIZE
        # The original sequence contains BOS and one final newline after the EOS label.
        targets += int(np.count_nonzero(packed[-1][slots]))
        tokens += int(packed[1][slots].sum() + np.count_nonzero(packed[-1][slots]))
        need(
            r['step'] == i
            and r['frame'] == frame
            and r['indices'] == list(idx)
            and r['lr'] == rate(i)
            and r['tokens'] == tokens
            and r['targets'] == targets
            and 0 <= r['norm'] < math.inf
            and math.isfinite(r['loss'])
            and sec < r['seconds'] <= result['train_seconds'],
            'Readout trace drift',
        )
        sec = r['seconds']
    need(i == data.STEPS, 'Missing updates')
    return dict(tokens=tokens, targets=targets)


def analyze(success, types, swaps):
    scores = {}
    pairs = {}
    gate = True
    for i in '12':
        joint = {}
        for kind in KINDS:
            names = [f'{kind}-{fold}{i}' for fold in 'ab']
            a, b = [success[k] for k in names]
            taught, omitted = combine(a, b), combine(b, a)
            joint[kind] = taught['joint']
            row = {
                side: {k: sum(v) for k, v in table.items()}
                for side, table in [('taught', taught), ('omitted', omitted)]
            }
            row['by_type'] = {
                k: sum(hit for t, hit in zip(types, taught['joint'], strict=True) if t == k)
                for k in data.RULES
            }
            row['wrong_target'] = {side: sum(swaps[k][side] for k in names) for side in ('taught', 'omitted')}
            scores[kind + i] = row
        pairs[i] = delta(types, joint['local'], joint['persistent'])
        a, b = [scores[k + i] for k in KINDS]
        gate = gate and (
            b['taught']['joint'] >= a['taught']['joint'] + 5
            and b['taught']['original'] >= a['taught']['original']
            and b['omitted']['joint'] >= a['omitted']['joint']
            and b['wrong_target']['taught'] < a['wrong_target']['taught']
        )
    return dict(scores=scores, paired=pairs, promising=gate)


def report(run, plan, timings):
    result = read(run / 'results.json')
    fits = result['fits']
    need(
        set(fits) == set(ARMS) and timings['readout']['observed_training_steps'] == TOTAL,
        'Incomplete readout',
    )
    rows = read(FACTS)
    tok = load_tokenizer(parent())
    dev = prior.fact_dev()[1]
    scorer = legacy_scorer()
    layouts = {fold: layout(tok, half(rows, fold)) for fold in 'ab'}
    success, metrics, swaps = {}, {}, {}
    for name in ARMS:
        _, fold, _ = spec(name)
        sample = half(rows, fold)
        fit = fits[name]
        folder = run / name
        training = trace(folder, fit, sample, layouts[fold])
        records, t = outputs(folder / 'probe.jsonl', 768, fit['probe'])
        answers, dt = outputs(folder / 'development.jsonl', 30, fit['dev'])
        need(all(r['method'] == 'causal' for r in answers), 'Noncausal output')
        success[name] = hits(records, [r['answer'] for r in rows])
        targets = {normalized(r['answer']) for r in sample}
        rev = Counter()
        for j, r in enumerate(records[576:]):
            if (
                r['stop_reason'] == 'complete'
                and not success[name]['joint'][j]
                and normalized(r['generated']) in targets
            ):
                rev['taught' if (j < 96) == (fold == 'a') else 'omitted'] += 1
        swaps[name] = rev
        metrics[name] = dict(
            training=training,
            development_facts=breadth(dev, answers, scorer)[0]['correct'],
            probe_seconds=round(t, 4),
            development_seconds=round(dt, 4),
            cutoffs=sum(r['stop_reason'] == 'token_limit' for r in records),
            development_cutoffs=sum(r['stop_reason'] == 'token_limit' for r in answers),
        )
    for i in '12':
        for fold in 'ab':
            a, b = [f'{kind}-{fold}{i}' for kind in KINDS]
            need(
                fits[a]['init'] == fits[b]['init'] and metrics[a]['training'] == metrics[b]['training'],
                'Unmatched fit',
            )
    return dict(
        coverage=plan['coverage'],
        training=fits,
        metrics=metrics,
        setup=result['setup'],
        device=result['device'],
        battery=cpu_reserve.audit(run, result, END),
        **analyze(success, [r['kind'] for r in rows], swaps),
    )
