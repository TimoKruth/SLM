"""Audit completed screening evidence and emit aggregate-only development metrics."""

import argparse
import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from statistics import mean

import numpy as np

from benchmark_eval.storage import sha
from benchmark_eval.tasks import legacy_scorer, load_tasks
from screening.launch import PHASES, verify
from screening.policy import PROMPTS, score
from screening.prepare import ARMS, DEV, MATH, MODEL, RECIPE, UPDATES, need
from slm.artifacts import load_tokenizer, resolve_model, validate_weights
from slm.breadth import EVALUATION_SOURCE_FAMILY


def read(path):
    return json.loads(path.read_bytes())


def timestamp(seconds):
    return datetime.fromtimestamp(seconds).astimezone().isoformat(timespec='milliseconds')


def resources(start, finish):
    path = Path.home() / 'Library/Application Support/PowerWatch/data/powerwatch.sqlite3'
    with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) as db:
        db.execute('PRAGMA query_only=ON')
        data = db.execute(
            'SELECT ts,100-cpu_idle,gpu_device,thermal_state,power_source FROM samples WHERE ts BETWEEN ? AND ? ORDER BY ts',
            (start, finish),
        ).fetchall()

    def average(i):
        values = [row[i] for row in data if row[i] is not None]
        return round(mean(values), 2) if values else None

    times = [start, *[r[0] for r in data], finish]
    return dict(
        samples=len(data),
        mean_cpu_percent=average(1),
        mean_gpu_percent=average(2),
        max_gap_seconds=round(max(b - a for a, b in zip(times, times[1:])), 3),
        normal=sum(r[3] == 'normal' for r in data),
        mains=sum(r[4] == 'AC Power' for r in data),
    )


def check_weights(path):
    """Scan all FP32 payloads without running inference or allocating a GPU model."""
    with path.open('rb') as stream:
        size = int.from_bytes(stream.read(8), 'little')
        header = json.loads(stream.read(size))
        need(all(t['dtype'] == 'F32' for k, t in header.items() if k != '__metadata__'), 'Non-FP32 weights')
        while block := stream.read(4 * 1024 * 1024):
            need(np.isfinite(np.frombuffer(block, dtype='<f4')).all(), 'Nonfinite weights')


def training(run, arm):
    folder = run / arm
    model = resolve_model(folder)
    trained = read(folder / 'trained.json')
    need(
        model.weights.parent.name == 'checkpoint-0001000' and validate_weights(model) == 97536768,
        'Unexpected model',
    )
    need(
        sha(model.weights) == trained['weights'] and sha(model.tokenizer) == sha(MODEL / 'tokenizer.json'),
        'Checkpoint changed',
    )
    check_weights(model.weights)
    load_tokenizer(model)
    steps = [json.loads(line) for line in (folder / 'steps.jsonl').read_bytes().splitlines()]
    need(len(steps) == UPDATES, 'Missing updates')
    ids, mask = np.load(run / f'{arm}.npy', allow_pickle=False)
    need(ids.shape == mask.shape == (2 * UPDATES, 1025), 'Wrong batch dimensions')
    need(
        np.all(mask <= 2) and np.all(ids[mask == 2] == 2) and np.all(ids[mask == 0] == 0),
        'Bad padding or weights',
    )
    need(not np.any(np.diff((mask > 0).astype(int)) > 0), 'Nonterminal padding')
    counts = read(run / 'coverage.json')['training'][arm]
    expected = sum((Counter(stats) for stats in counts.values()), Counter())
    need(
        expected['extra_eos'] == np.count_nonzero(mask == 2)
        and expected['records'] == np.count_nonzero(ids == 2),
        'EOS mismatch',
    )
    tokens = 0
    for i, step in enumerate(steps, 1):
        tokens += int(np.count_nonzero(mask[2 * i - 2 : 2 * i, 1:]))
        need(step['step'] == i and step['tokens'] == tokens, 'Update counter drift')
        need(step['lr'] == RECIPE['lr'] * min(1.0, i / RECIPE['warmup']), 'Schedule drift')
        need(all(math.isfinite(step[k]) for k in ('loss', 'norm')), 'Nonfinite update')
    need(
        all(trained[k] == v for k, v in steps[-1].items()) and tokens == expected['tokens'],
        'Terminal mismatch',
    )
    return dict(
        updates=UPDATES,
        targets=tokens,
        weights_sha256=trained['weights'],
        seconds=round(trained['seconds'], 3),
        changed=expected['changed'],
        extra_eos=expected['extra_eos'],
        step_log_sha256=sha(folder / 'steps.jsonl'),
    )


def macro(sources):
    rates = [
        Fraction(v['correct'], v['scored']) for k, v in sources.items() if k not in MATH and v.get('scored')
    ]
    need(bool(rates), 'No non-math sources')
    return sum(rates) / len(rates)


def decision(control, candidate):
    math0 = control['by_family']['mathematics']
    math1 = candidate['by_family']['mathematics']
    need(math0['scored'] == math1['scored'], 'Different mathematics denominators')
    delta = macro(candidate['by_source']) - macro(control['by_source'])
    gates = dict(
        more_math_correct=math1['correct'] > math0['correct'],
        fewer_repetitive_cutoffs=math1['repetitive_cutoff'] < math0['repetitive_cutoff'],
        nonmath_within_one_point=delta >= Fraction(-1, 100),
    )
    return dict(
        **gates, nonmath_delta_pp=round(100 * float(delta), 4), eligible_for_replication=all(gates.values())
    )


def evaluate(folder, style, tasks, scorer):
    by_source = defaultdict(Counter)
    by_family = defaultdict(Counter)
    totals = Counter()
    answers = []
    meta = read(folder / (style + '.json'))
    raw = (folder / (style + '.jsonl')).read_bytes()
    need(raw.endswith(b'\n') and hashlib.sha256(raw).hexdigest() == meta['journal'], 'Journal changed')
    for task, line in zip(tasks, raw.splitlines(), strict=True):
        row = json.loads(line)
        source = task['source']
        need((source, task['id']) == (row['source'], row['id']), 'Unpaired task')
        need(type(row['tokens']) is int and 0 <= row['tokens'] <= 256, 'Unexpected token count')
        need(row['stop'] == ('token_limit' if row['tokens'] == 256 else 'special_token'), 'Stop mismatch')
        metrics = score(task, style, row, scorer)
        need(dict(metrics) == row['metrics'], 'Score replay failed')
        answers.append(metrics.get('correct'))
        by_source[source].update(metrics)
        by_family[EVALUATION_SOURCE_FAMILY[source]].update(metrics)
        totals.update(metrics)
    need(
        meta['completed'] == totals['attempted'] == 1269
        and totals['scored'] == 1064
        and totals['unscored'] == 205,
        'Coverage mismatch',
    )
    need(len(by_source) == 46 and len(by_family) == 13, 'Sources missing')
    return dict(
        journal_sha256=meta['journal'],
        seconds=round(meta['seconds'], 3),
        totals=totals,
        by_source=by_source,
        by_family=by_family,
        nonmath_macro_pct=round(float(macro(by_source)) * 100, 4),
    ), answers


def pairs(first, second):
    need(all((a is None) == (b is None) for a, b in zip(first, second, strict=True)), 'Inconsistent coverage')
    counts = Counter(zip(first, second, strict=True))
    return dict(
        both_correct=counts[1, 1],
        control_only=counts[1, 0],
        candidate_only=counts[0, 1],
        both_missed=counts[0, 0],
        unscored=counts[None, None],
    )


def audit(run, digest):
    verify(run, digest, full=True)
    state = read(run / 'status.json')
    auth = read(run / 'authorization.json')
    need(
        state['status'] == 'completed' and state['completed'] == PHASES and not (run / 'STOP').exists(),
        'Incomplete campaign',
    )
    need(
        auth['plan_sha256'] == digest and auth['explicit_start'] is True and auth['automatic_retry'] is False,
        'Authorization mismatch',
    )
    start, finish = auth['start'], state['heartbeat']
    need(
        start < finish <= state['deadline'] == auth['deadline'] == start + RECIPE['wall_seconds'],
        'Invalid window',
    )
    phases = {}
    for phase in PHASES:
        timing = read(run / 'performance' / phase / 'timings.json')
        need(
            timing['mode'] == 'light' and timing['status'] == 'completed' and not timing['errors'],
            'Light monitoring incomplete',
        )
        if phase.endswith('-train'):
            need(timing['observed_training_steps'] == UPDATES, 'Step monitor mismatch')
        phases[phase] = round(timing['elapsed_seconds'], 3)
    results = {}
    outcomes = {}
    tasks = load_tasks(DEV)
    scorer = legacy_scorer()
    for arm in ARMS:
        results[arm] = dict(training=training(run, arm))
        for style in PROMPTS:
            results[arm][style], outcomes[arm, style] = evaluate(run / arm, style, tasks, scorer)
            if arm != 'A':
                results[arm][style]['paired_vs_control'] = pairs(outcomes['A', style], outcomes[arm, style])
        if arm != 'A':
            results[arm]['screen'] = decision(results['A']['original'], results[arm]['original'])
    return dict(
        plan_sha256=digest,
        started=timestamp(start),
        finished=timestamp(finish),
        deadline=timestamp(state['deadline']),
        seconds=round(finish - start, 3),
        available_gib=round(auth['available_bytes'] / 2**30, 2),
        powerwatch=resources(start, finish),
        light_phase_seconds=phases,
        arms=results,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.run.resolve(), args.plan_sha256), sort_keys=True, indent=2))
