"""Separate CPU execution of the registered factual binding design."""

from datetime import datetime

from benchmark_eval.prepare import ROOT
from benchmark_eval.tasks import legacy_scorer, normalized
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import cpu_reserve
from . import study_binding as original
from .study_binding import (
    ARMS,
    FACTS,
    KINDS,
    TOTAL,
    analyze,
    batches,
    breadth,
    data,
    half,
    hits,
    outputs,
    parent,
    prior,
    promising,
    spec,
    trace,
)

END = datetime.fromisoformat('2026-12-31T19:25:00+01:00').timestamp()
RUN = ROOT / 'runs/binding-cpu-2026-12-31'
REPORTS = ROOT / 'reports/binding-cpu-2026-12-31'
RECIPE = dict(original.RECIPE, device='cpu', seconds=10800, cutoff=END)


def worker(phase):
    return 'fastcycle.day_worker'


def inputs(run):
    return original.inputs(run) + [
        REPORTS / 'PROTOCOL.md',
        *(
            ROOT / 'fastcycle' / f'{name}.py'
            for name in ('study_binding', 'day_launch', 'day_worker', 'cpu_reserve')
        ),
    ]


def prepare(run):
    need(run == RUN, 'Wrong experiment directory')
    return original.prepare(run)


def report(run, plan, timings):
    inventory = read(run / 'results.json')
    results = inventory['fits']
    need(
        set(results) == {'start', *ARMS} and timings['binding']['observed_training_steps'] == TOTAL,
        'Incomplete study',
    )
    rows = read(FACTS)
    tok = load_tokenizer(parent())
    scorer = legacy_scorer()
    dev = prior.fact_dev()[1]
    expected = [r['answer'] for r in rows]
    metrics, success, logs, swaps = {}, {}, {}, {}
    for k, item in results.items():
        folder = run / k
        records, t = outputs(folder / 'probe.jsonl', 768, item['probe'])
        success[k] = hits(records, expected)
        answers, dt = outputs(folder / 'development.jsonl', 30, item['dev'])
        need(all(r['method'] == 'causal' for r in answers), 'Changed route')
        metrics[k] = dict(
            development_facts=breadth(dev, answers, scorer)[0]['correct'],
            development_seconds=round(dt, 4),
            development_cutoffs=sum(r['stop_reason'] == 'token_limit' for r in answers),
            probe_seconds=round(t, 4),
            cutoffs=sum(r['stop_reason'] == 'token_limit' for r in records),
        )
        if k == 'start':
            continue
        _, fold, _, _ = spec(k)
        sample = half(rows, fold)
        trained = {normalized(r['answer']) for r in sample}
        swaps[k] = dict(taught=0, omitted=0)
        for j, r in enumerate(records[576:]):
            if (
                r['stop_reason'] == 'complete'
                and not success[k]['joint'][j]
                and normalized(r['generated']) in trained
            ):
                swaps[k]['taught' if (j < 96) == (fold == 'a') else 'omitted'] += 1
        packed = batches.training_frames(data.pack(tok, sample, False))
        logs[k], metrics[k]['training'] = trace(folder, item, packed, sample)
    for i in '12':
        for fold in 'ab':
            names = [f'{kind}-{fold}{i}' for kind in KINDS]
            a, b, c, d = [logs[k] for k in names]
            need(
                a == d
                and b == c
                and all(metrics[k]['training'] == metrics[names[0]]['training'] for k in names),
                'Unmatched batches',
            )
            sample = half(rows, fold)
            batches.validate(sample, batches.training_frames(data.pack(tok, sample, False)), a, b)
    scores, paired = analyze(success, [r['kind'] for r in rows], swaps)
    return dict(
        coverage=plan['coverage'],
        training=results,
        metrics=metrics,
        scores=scores,
        paired=paired,
        promising=promising(scores),
        device=inventory['device'],
        battery=cpu_reserve.audit(run, inventory, END),
    )
