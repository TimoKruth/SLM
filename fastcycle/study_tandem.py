"""One lease, two independent model and Adam states, one synchronized time ledger."""

import math
from collections import Counter

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from screening.prepare import need, original_inputs, verify_inputs
from tools.screen_report import check_weights, read

from . import gap, study_interleave, tandem_data
from .options import parse_options
from .run import inputs as freeze
from .run import verify
from .study_blind import delta

RUN = ROOT / 'runs/tandem-2027-01-01'
REPORT = ROOT / 'reports/tandem-2027-01-01'
PHASE = 'tandem'
TRACKS = {
    '98m': dict(
        parameters=97539072, layers=12, dim=768, heads=12, hidden=2048, peak=1e-5, period=2, initial=gap.BASE
    ),
    '351m': dict(
        parameters=350806016,
        layers=26,
        dim=1024,
        heads=16,
        hidden=2816,
        peak=2.5e-4,
        period=4,
        initial='random',
    ),
}
RECIPE = dict(
    phases=[PHASE],
    seconds=7200,
    active_seconds=1800,
    seed=27010301,
    order_seed=27010302,
    tracks=TRACKS,
    save_seconds=300,
    shutdown_reserve=180,
    context=1024,
    batch=2,
    consistency=0.25,
)
FILES = ['coverage.json', 'keep.npz', 'requests.json', 'retire.json', 'labels.json', 'training.json']


def worker(phase):
    need(phase == PHASE, 'Invalid phase')
    return 'fastcycle.tandem_worker'


def inputs(run):
    need(run == RUN and run.resolve() == run, 'Invalid directory')
    return [
        *study_interleave.fixed(study_interleave.RUN),
        gap.WEIGHTS,
        REPORT / 'PROTOCOL.md',
        study_interleave.RUN / 'retire.json',
        study_interleave.REPORT / 'preparation.json',
        *(run / p for p in FILES),
        *(
            ROOT / 'fastcycle' / (name + '.py')
            for name in (
                'study_interleave',
                'calculation',
                'alignment',
                'selection',
                'select_worker',
                'adapter',
                'option_data',
                'study_transfer',
                'study_options',
                'study_reader',
                'grounding_data',
                'study_grounding',
                'evidence',
                'study_exam',
                'study_grounding_eval',
                'reader_inference',
                'study_reader_eval',
                'option_inference',
                'joint_inference',
                'study_joint_eval',
                'study_joint_speed',
                'study_fallback',
                'compact',
                'study_compact',
                'study_composition',
                'worked',
                'study_depth',
                'study_long',
                'study_ablation',
                'study_learning',
                'recall_data',
                'recovery',
                'transfer_worker',
                'retired_interleave',
                'study_blind',
                'gap',
                'study_joint',
                'joint_model',
                'joint_batch',
                'choice_order',
                'span_model',
                'option_model',
                'bounded_pool',
                'long_data',
                'tandem_data',
                'tandem_worker',
            )
        ),
    ]


def quarantine(entries, masks, rows):
    groups = {g for g, _ in entries}
    stems = {tandem_data.identity(p) for _, p in entries}
    bodies = {b for _, p in entries if (b := tandem_data.body_key(p))}
    need(None not in stems and len(groups) == len(entries) > 0, 'Invalid panel groups')
    pending = set(map(tuple, entries))
    offsets = Counter()
    for r in rows:
        g, p, s = r['group'], r['prompt'], r['source']
        if r['split'] == 'train':
            need(g not in groups, 'Ranking group in training')
            continue
        need(r['split'] == 'dev', 'Unexpected split')
        keep = masks[s + '.dev']
        i = offsets[s]
        offsets[s] += 1
        if (g, p) in pending:
            need(keep[i], 'Panel missing from eligible dev')
            pending.remove((g, p))
        if (
            g in groups
            or tandem_data.body_key(p) in bodies
            or (s in tandem_data.SOURCES and tandem_data.identity(p) in stems)
        ):
            keep[i] = False
    need(
        not pending and all(offsets[k[:-4]] == len(v) for k, v in masks.items() if k.endswith('.dev')),
        'Incomplete quarantine',
    )
    return {s: int(masks[s + '.dev'].sum()) for s in offsets}


def freeze_plan():
    import sys

    verify_inputs(original_inputs())
    need(
        not (RUN / 'plan.json').exists()
        and not (RUN / 'STOP').exists()
        and not (RUN / 'authorization.json').exists(),
        'Used directory',
    )
    need(sha(gap.WEIGHTS) == gap.BASE, 'Wrong joint parent')
    check_weights(gap.WEIGHTS)
    # Quarantine the ranking groups from teacher-forced loss before the plan is sealed.
    coverage = read(RUN / 'coverage.json')
    entries = read(RUN / 'retire.json')
    need([p for _, p in entries] == read(RUN / 'requests.json'), 'Changed panel')
    with np.load(RUN / 'keep.npz', allow_pickle=False) as archive:
        masks = {k: archive[k] for k in archive.files}
    counts = quarantine(entries, masks, tandem_data.records(RUN))
    need(
        coverage['items'] == len(entries)
        and sum(counts.values()) <= coverage['dev']['records'] - len(entries),
        'Insufficient quarantine',
    )
    coverage['quarantined'] = coverage['dev']['records'] - sum(counts.values())
    coverage['dev'] = dict(
        records=sum(counts.values()), by_source=counts, sources=sum(v > 0 for v in counts.values())
    )
    with (RUN / 'quarantine.npz').open('xb') as f:
        np.savez(f, **masks)
    (RUN / 'quarantine.npz').replace(RUN / 'keep.npz')
    write(RUN / 'coverage.json', coverage)
    module = sys.modules[__name__]
    need(__name__ == 'fastcycle.study_tandem', 'Import module for preparation')
    plan = dict(module=__name__, recipe=RECIPE, coverage=coverage, inputs=freeze(module, RUN))
    write(RUN / 'plan.json', plan)
    digest = sha(RUN / 'plan.json')
    verify(module, RUN, digest)
    return digest


def rate(track, step, tokens):
    frac = min(1.0, tokens / 200000000)
    return TRACKS[track]['peak'] * min(1.0, (step + 1) / 100) * (0.55 + 0.45 * math.cos(math.pi * frac))


def next_track(seconds, limit):
    need(set(seconds) == set(TRACKS) and all(0 <= v < math.inf for v in seconds.values()), 'Invalid ledger')
    return min((k for k in TRACKS if seconds[k] < limit), key=seconds.get, default=None)


def predictions(scores, prompts):
    need(scores.shape == (len(prompts), 2, 8), 'Bad logits shape')
    output = []
    for p, s in zip(prompts, scores, strict=True):
        n = len(parse_options(p).texts)
        need(
            4 <= n <= 8 and np.isfinite(s[:, :n]).all() and np.isnan(s[:, n:]).all(), 'Invalid choice scores'
        )
        output.append(int(s[:, :n].astype(np.float64).mean(axis=0).argmax()))
    return output


def score(run, digest):
    lock = read(run / 'locked.json')
    need(
        lock['plan'] == digest
        and set(lock['journals']) == {k + '-' + t for k in TRACKS for t in ('start', 'end')},
        'Incomplete endpoints',
    )
    prompts = read(run / 'requests.json')
    decisions = {}
    for name, h in lock['journals'].items():
        path = run / (name + '.npy')
        need(sha(path) == h, 'Changed predictions')
        decisions[name] = predictions(np.load(path, allow_pickle=False), prompts)
    labels = read(run / 'labels.json')
    need(
        len(labels) == len(prompts)
        and all(0 <= y < len(parse_options(p).texts) for (_, y), p in zip(labels, prompts, strict=True)),
        'Wrong panel',
    )
    sources, ys = zip(*labels, strict=True)
    results = {}
    for name in TRACKS:
        hits = [
            [int(y == v) for y, v in zip(ys, decisions[name + '-' + t], strict=True)]
            for t in ('start', 'end')
        ]
        table = {}
        for i, s in enumerate(sources):
            table.setdefault(s, Counter()).update(tasks=1, initial=hits[0][i], final=hits[1][i])
        results[name] = dict(paired=delta(sources, *hits), by_source=table)
    return results
