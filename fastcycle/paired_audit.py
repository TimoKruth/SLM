"""Replay paired-swap journals and reconstruct seed contrasts without MLX inference."""

import json
import math
from statistics import median

import numpy as np

from benchmark_eval.storage import sha
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import check_weights, read

from . import cpu_reserve
from .study_blind import delta


def trace(study, folder, fit, layout, rows):
    seed, _, _, _ = study.spec(folder.name)
    path = folder / 'adapter.safetensors'
    log = folder / 'steps.jsonl'
    need(sha(path) == fit['weights'] and sha(log) == fit['steps'], 'Changed fit')
    check_weights(path)
    with path.open('rb') as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
    need(
        {k: v['shape'] for k, v in header.items() if k != '__metadata__'}
        == dict(left=[768, 464], right=[464, 768], gate=[768, 2]),
        'Wrong gate dimensions',
    )
    tokens = targets = 0
    elapsed = 0
    for i, (line, (frame, idx)) in enumerate(
        zip(log.read_bytes().splitlines(), study.batches.schedule(rows, seed, False), strict=True), 1
    ):
        slots = np.array(idx) + frame * 96
        tokens += int(layout[1][slots].sum() + np.count_nonzero(layout[-1][slots]))
        targets += int(np.count_nonzero(layout[-1][slots]))
        r = json.loads(line)
        need(
            r['step'] == i
            and r['frame'] == frame
            and r['indices'] == list(idx)
            and r['lr'] == study.rate(i)
            and r['tokens'] == tokens
            and r['targets'] == targets
            and math.isfinite(r['loss'])
            and 0 <= r['norm'] < math.inf
            and elapsed < r['seconds'] <= fit['train_seconds'],
            'Changed training trace',
        )
        elapsed = r['seconds']
    need(i == 384, 'Missing steps')
    return dict(tokens=tokens, targets=targets)


def replay(run, tok, info, arms):
    path = run / 'answers.jsonl'
    need(sha(path) == info['responses'], 'Changed responses')
    records = {k: [] for k in arms}
    times = []
    seconds = 0.0
    stops = {tok.token_to_id(t) for t in ('<eos>', '<bos>', '<pad>', '<question>')}
    for j, line in enumerate(path.read_bytes().splitlines()):
        row = json.loads(line)
        need(row['offset'] == 8 * j and set(row['ids']) == set(arms) and row['shared'] > 0, 'Missing output')
        seconds += row['shared']
        if j % 12 == 0:
            need(
                row['reference'] == row['ids'] and row['direct'] > 0 and row['direct_first'] == (j % 24 == 0),
                'Cache drift',
            )
            times.append(dict(shared=row['shared'], direct=row['direct'], direct_first=row['direct_first']))
            seconds += row['direct']
        else:
            need('reference' not in row and 'direct' not in row, 'Extra pass')
        for k, outputs in row['ids'].items():
            need(len(outputs) == 8, 'Missing batch')
            for seq in outputs:
                need(
                    len(seq) <= 16 and all(type(i) is int and 0 <= i < 16384 and i not in stops for i in seq),
                    'Bad token',
                )
                records[k].append(
                    dict(
                        method='causal',
                        generated=tok.decode(seq),
                        generated_tokens=len(seq),
                        stop_reason='token_limit' if len(seq) == 16 else 'complete',
                    )
                )
    need(j == 143 and len(times) == 12, 'Bad probe coverage')
    return records, dict(comparisons=times, seconds=seconds, checked=len(times) * 8 * len(arms))


def analyze(study, fits, metrics, primary):
    totals, paired, passes = {}, {}, {}
    for i in study.IDS:
        for fold in 'ab':
            names = [f'{kind}-{fold}{i}' for kind in study.KINDS]
            need(
                len({fits[n]['init'] for n in names}) == 1
                and all(metrics[n]['training'] == metrics[names[0]]['training'] for n in names),
                'Unmatched fit',
            )
        base = study.KINDS[0]
        ref = primary[f'{base}-a{i}'] + primary[f'{base}-b{i}']
        for kind in study.KINDS:
            names = [f'{kind}-{fold}{i}' for fold in 'ab']
            passes[kind + i] = all(fits[n]['gates'][j][j] >= 0.90 for n in names for j in (0, 1))
            counts = {}
            for side in ('taught', 'omitted'):
                counts[side] = {}
                for form in study.data.FORMS:
                    a, b = [metrics[n][side][form] for n in names]
                    counts[side][form] = {k: a[k] + b[k] for k in a}
            totals[kind + i] = counts
            if kind != base:
                paired[kind + i] = delta([0] * 48 + [1] * 48, ref, primary[names[0]] + primary[names[1]])
    primary_kind = study.KINDS[-1]
    changes = [
        paired[primary_kind + i]['candidate'] - paired[primary_kind + i]['baseline'] for i in study.IDS
    ]
    wins = sum(v > 0 for v in changes)
    losses = sum(v < 0 for v in changes)
    n = wins + losses
    probability = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(wins, losses) + 1)) / 2**n)
    errors = [
        sum(totals[k + i]['taught']['changed']['other'] for i in study.IDS) for k in (base, primary_kind)
    ]
    gate = (
        wins == len(study.IDS)
        and median(changes) >= 5
        and errors[1] < errors[0]
        and sum(passes[primary_kind + i] for i in study.IDS) >= 5
    )
    return dict(
        scores=totals,
        paired=paired,
        routing=passes,
        wins=wins,
        losses=losses,
        sign_probability=probability,
        median_change=median(changes),
        promising=gate,
    )


def report(study, run, plan, timings):
    ARMS, TOTAL, data, half = study.ARMS, study.TOTAL, study.data, study.half
    info = read(run / 'results.json')
    fits = info['fits']
    need(
        set(fits) == set(ARMS) and timings[study.PHASE]['observed_training_steps'] == TOTAL,
        'Incomplete study',
    )
    rows = read(study.COHORT)
    tok = load_tokenizer(study.parent())
    layouts = {fold: data.layout(tok, half(rows, fold))[0] for fold in 'ab'}
    records, cache = replay(run, tok, info, ARMS)
    metrics, primary = {}, {}
    for name in ARMS:
        _, fold, _, _ = study.spec(name)
        m = dict(training=trace(study, run / name, fits[name], layouts[fold], half(rows, fold)))
        offset = 0
        for f in 'ab':
            side = 'taught' if f == fold else 'omitted'
            m[side] = {}
            for form in data.FORMS:
                m[side][form], paired = data.score(records[name][offset : offset + 192], half(rows, f), form)
                if side == 'taught' and form == 'changed':
                    primary[name] = paired
                offset += 192
        metrics[name] = m

    for fold in 'ab':
        path = run / (fold + '.npy')
        need(
            sha(path) == info['setup'][fold]['frequencies']
            and np.array_equal(np.load(path, allow_pickle=False), study.counts(tok, half(rows, fold))),
            'Token frequency drift',
        )
    return dict(
        device=info['device'],
        coverage=plan['coverage'],
        training=fits,
        metrics=metrics,
        setup=info['setup'],
        battery=cpu_reserve.audit(run, info, study.END),
        cache=cache,
        **analyze(study, fits, metrics, primary),
    )
