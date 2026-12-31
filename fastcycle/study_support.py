"""One locked comparison using training documents and a disjoint subject list."""

import secrets
from collections import Counter
from types import SimpleNamespace

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from screening.prepare import need
from tools.screen_report import read

from . import cpu_reserve
from . import study_context as prior
from . import support_panel as panel
from . import support_rank as rank
from .options import LIMIT, parse_options
from .run import inputs as freeze
from .study_acquisition import FACTS
from .study_blind import delta
from .study_day import END

RUN = ROOT / 'runs/support-2026-12-31'
REPORTS = ROOT / 'reports/support-2026-12-31'
AUTHORS = ROOT / 'runs/author-pairs-2026-12-31/cohort.json'
TRAIN = prior.RUN / 'train.jsonl'
LOGITS = prior.RUN / 'train-logits.npy'
RECIPE = dict(
    phases=['support'],
    seconds=3600,
    device='cpu',
    cutoff=END,
    base=prior.RECIPE['base'],
    train='3b6c1c4056f85e3382d72215246380fd8229b34869e0f3e90c4280e74654dca6',
    logits='859bc9fe15e99b2d81e0ac87317565c8444092cb4f25373ee844c34f7efe1976',
    source=panel.source.DIGEST,
    arms=list(rank.ARMS),
)


def worker(phase):
    return 'fastcycle.support_worker'


def fixed(run):
    return prior.inputs(prior.RUN) + [
        REPORTS / 'PROTOCOL.md',
        AUTHORS,
        FACTS,
        LOGITS,
        panel.source.SOURCE,
        prior.RUN / 'plan.json',
        prior.RUN / 'results.json',
        prior.REPORTS / 'aggregate.json',
        *(
            ROOT / 'fastcycle' / f'{k}.py'
            for k in (
                'study_context',
                'study_acquisition',
                'support_worker',
                'support_panel',
                'support_rank',
                'support_launch',
            )
        ),
    ]


def inputs(run):
    return fixed(run) + [run / 'lock.json', run / 'requests.json']


def training():
    need(sha(TRAIN) == RECIPE['train'] and sha(LOGITS) == RECIPE['logits'], 'Context training drift')
    logits = np.load(LOGITS, allow_pickle=False)
    rows = prior.examples(TRAIN)
    need(logits.shape == (len(rows), LIMIT) and len(rows) == 23943, 'Missing training rows')
    ids = np.flatnonzero(np.isfinite(logits).sum(axis=1) >= 4)
    examples = [rows[i] for i in ids]
    for r, logit in zip(examples, logits[ids], strict=True):
        n = len(parse_options(r['prompt']).answers)
        need(
            4 <= n <= LIMIT
            and 0 <= r['target'] < n
            and np.isfinite(logit[:n]).all()
            and np.isneginf(logit[n:]).all(),
            'Bad answer layout',
        )
    return examples, logits[ids].astype(np.float64), np.array([r['target'] for r in examples])


def prepare(run):
    need(run == RUN and sha(prior.first.gap.WEIGHTS) == RECIPE['base'], 'Wrong comparison')
    policy = SimpleNamespace(__file__=__file__, inputs=fixed)
    lock = freeze(policy, run)
    write(run / 'lock.json', lock)
    rows, _, _ = training()
    seed = secrets.token_hex(32)
    selected, info = panel.draw(seed)
    write(run / 'selection.json', dict(seed=seed, indices=[i for i, _, _ in selected]))
    write(run / 'requests.json', [p for _, _, p in selected])
    need(lock == freeze(policy, run), 'Changed inputs during sampling')
    return dict(training=Counter(r['source'] for r in rows), draw=info, key=sha(run / 'selection.json'))


def unlock(run, coverage):
    import pyarrow.parquet as pq

    key = run / 'selection.json'
    need(sha(key) == coverage['key'], 'Altered private selection')
    held = read(key)
    selected, info = panel.draw(held['seed'])
    indices, subjects, prompts = zip(*selected, strict=True)
    need(
        info == coverage['draw']
        and list(indices) == held['indices']
        and list(prompts) == read(run / 'requests.json'),
        'Failed selection replay',
    )
    answers = pq.read_table(panel.source.SOURCE, columns=['answer']).column('answer')
    targets = [answers[i].as_py() for i in indices]
    need(all(type(y) is int and 0 <= y < 4 for y in targets), 'Invalid label')
    return subjects, targets


def summarize(choices, subjects, targets):
    hits = {k: [int(a == b) for a, b in zip(v, targets, strict=True)] for k, v in choices.items()}
    table = {}
    for i, subject in enumerate(subjects):
        row = table.setdefault(subject, Counter())
        row.update({'tasks': 1, **{name: h[i] for name, h in hits.items()}})
    pairs = {k: delta(subjects, hits['control'], hits[k]) for k in rank.ARMS[1:]}
    pairs['vs_prior'] = delta(subjects, hits['prior'], hits['supported'])
    macro = 100 * sum((v['supported'] - v['control']) / v['tasks'] for v in table.values()) / len(table)
    return dict(
        correct={k: sum(h) for k, h in hits.items()},
        by_subject=table,
        paired=pairs,
        macro_pp=round(macro, 6),
        advance=(macro > 0 and all(pairs[k]['interval_pp'][0] > 0 for k in ('supported', 'vs_prior'))),
    )


def verify_fit(run, info):
    rows, base, y = training()
    train = np.load(run / 'training.npy', allow_pickle=False)
    need(train.shape == (len(rows), LIMIT, rank.N), 'Missing training features')
    x = rank.center(train, base)
    with np.load(run / 'fit.npz', allow_pickle=False) as file:
        fit = dict(file)
    expected = np.maximum(np.sqrt((x * x).sum(axis=(0, 1)) / np.isfinite(base).sum()), 1e-8)
    need(np.allclose(fit['scale'], expected, rtol=1e-9, atol=0), 'Changed training scales')
    for name in rank.ARMS[1:]:
        data, offset = rank.design(x / fit['scale'], base, name)
        loss, g, _ = rank.objective(data, offset, y, fit[name])
        need(np.linalg.norm(g) < 1e-6 and abs(loss - info['models'][name]['loss']) < 1e-8, 'Invalid fit')
    return fit


def report(run, plan, timings):
    info = read(run / 'results.json')
    names = ['training.npy', 'fit.npz', 'locked.json', 'external.npy', 'orders.npy', 'choices.json']
    need(info['hashes'] == {k: sha(run / k) for k in names}, 'Changed support journal')
    lock = read(run / 'locked.json')
    auth = read(run / 'authorization.json')
    need(
        lock['fit'] == sha(run / 'fit.npz')
        and lock['plan'] == sha(run / 'plan.json')
        and auth['start'] <= lock['at'] <= info['inference_start'] < read(run / 'status.json')['heartbeat'],
        'Lock mismatch',
    )
    need(
        sum(m['steps'] for m in info['models'].values()) == timings['support']['observed_training_steps'],
        'Step mismatch',
    )
    fit = verify_fit(run, info)
    coverage = plan['coverage']
    n = coverage['draw']['tasks']
    x = np.load(run / 'external.npy', allow_pickle=False)
    scores = np.load(run / 'orders.npy', allow_pickle=False)
    need(
        scores.shape == (n, 2, 4) and np.isfinite(scores).all() and x.shape == (n, LIMIT, rank.N),
        'Missing predictions',
    )
    choices = rank.predict(x, base_scores(scores), fit)
    need(
        choices == read(run / 'choices.json')
        and all(len(v) == n and all(0 <= i < 4 for i in v) for v in choices.values()),
        'Choice mismatch',
    )
    power = cpu_reserve.audit(run, info, END)
    subjects, targets = unlock(run, coverage)
    return dict(
        coverage=coverage,
        device=info['device'],
        battery=power,
        stages=info['stages'],
        index=info['index'],
        models=info['models'],
        coefficients={k: v.tolist() for k, v in fit.items()},
        **summarize(choices, subjects, targets),
    )


def base_scores(orders):
    base = np.full((len(orders), LIMIT), -np.inf)
    base[:, :4] = orders.astype(np.float64).mean(axis=1)
    return base
