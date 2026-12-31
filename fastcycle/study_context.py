"""Screen contextual residual heads on the complete fixed choice-development route."""

import json
import math
import random
from collections import Counter, defaultdict

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import legacy_scorer
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import context_choice as head
from . import cpu_reserve
from . import study_capped as training
from . import study_lexical as first
from .options import LIMIT, encode_options, parse_options
from .study_blind import delta
from .study_day import END
from .study_joint import parent

RUN = ROOT / 'runs/context-choice-2026-12-31'
REPORTS = ROOT / 'reports/context-choice-2026-12-31'
SOURCE = training.RUN / 'train.jsonl'
REQUESTS = training.RUN / 'requests.json'
RECIPE = dict(
    phases=['context'],
    device='cpu',
    seconds=9000,
    cutoff=END,
    source_seed=311210,
    seeds=[311211, 311212],
    batch=64,
    epochs=3,
    cap=1000,
    base=first.gap.BASE,
    train='8232a3391a4d1ac0ded2cbf01f7245ee05153501feff5ef245359d856902c416',
)
ARMS = ('control', 'first', 'second', 'mean')


def worker(phase):
    return 'fastcycle.context_worker'


def inputs(run):
    return first.inputs(training.RUN) + [
        REPORTS / 'PROTOCOL.md',
        ROOT / 'reports/binding-cpu-2026-12-31/PROTOCOL.md',
        training.RUN / 'plan.json',
        first.gap.WEIGHTS,
        *parent().inputs,
        run / 'train.jsonl',
        *(
            ROOT / 'fastcycle' / f'{k}.py'
            for k in (
                'study_capped',
                'bounded_pool',
                'study_binding',
                'binding_data',
                'study_day',
                'cpu_reserve',
                'context_choice',
                'context_worker',
                'context_launch',
            )
        ),
    ]


def examples(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def prepare(run):
    need(
        run == RUN and sha(SOURCE) == RECIPE['train'] and sha(first.gap.WEIGHTS) == RECIPE['base'],
        'Wrong parent',
    )
    need(
        sha(first.SCORES) == first.RECIPE['scores'] and read(REQUESTS) == first.partition()[2],
        'Wrong control',
    )
    tok = load_tokenizer(parent())
    rows = examples(SOURCE)
    need(len(rows) == 78852, 'Source drift')
    random.Random(RECIPE['source_seed']).shuffle(rows)
    counts = Counter()
    lengths = []
    with (run / 'train.jsonl').open('x') as out:
        for r in rows:
            src = r['source']
            if counts[src] >= RECIPE['cap']:
                continue
            e = encode_options(tok, parse_options(r['prompt']))
            if not e or len(e) > 256:
                continue
            need(0 <= r['target'] < len(e.options), 'Invalid target')
            counts[src] += 1
            lengths.append(len(e))
            out.write(json.dumps(r) + '\n')
    need(len(lengths) >= 10000 and len(counts) >= 20, 'Insufficient training set')
    dev = [len(encode_options(tok, parse_options(q))) for q in read(REQUESTS)]
    need(len(dev) == 723, 'Development coverage')
    return dict(
        training=len(lengths),
        development=len(dev),
        by_source=counts,
        encoded_tokens=2 * (sum(lengths) + sum(dev)),
        steps=6 * math.ceil(len(lengths) / 64),
    )


def summarize(rows):
    sources, targets, choices, _ = zip(*rows, strict=True)
    hits = {name: [int(c[name] == y) for c, y in zip(choices, targets, strict=True)] for name in ARMS}
    by_source = defaultdict(Counter)
    for i, src in enumerate(sources):
        by_source[src].update({'tasks': 1, **{name: h[i] for name, h in hits.items()}})
    return dict(
        tasks=len(rows),
        by_source=by_source,
        correct={k: sum(h) for k, h in hits.items()},
        changed={name: sum(c[name] != c['control'] for c in choices) for name in ARMS[1:]},
        paired={k: delta(sources, hits['control'], hits[k]) for k in ARMS[1:]},
    )


def advance(all_rows, small, many):
    a = all_rows['correct']
    return (
        a['mean'] >= a['control'] + 8
        and min(a['first'], a['second']) > a['control']
        and all(group['correct']['mean'] >= group['correct']['control'] for group in (small, many))
    )


def report(run, plan, timings):
    info = read(run / 'results.json')
    cov = plan['coverage']
    need(info['steps'] == cov['steps'] == timings['context']['observed_training_steps'], 'Step count')
    names = [
        'train.npy',
        'eval.npy',
        'train-logits.npy',
        'eval-logits.npy',
        'choices.json',
        'first.npz',
        'second.npz',
        'trace.jsonl',
    ]
    need(info['hashes'] == {name: sha(run / name) for name in names}, 'Artifact drift')
    train = examples(run / 'train.jsonl')
    need(
        Counter(r['source'] for r in train) == cov['by_source'] and len(train) == cov['training'],
        'Source drift',
    )
    lines = iter((run / 'trace.jsonl').read_bytes().splitlines())
    x = np.load(run / 'eval.npy', allow_pickle=False)
    base = np.load(run / 'eval-logits.npy', allow_pickle=False)
    need(
        x.shape == (723, LIMIT, head.WIDTH) and np.isfinite(x).all() and base.shape == (723, LIMIT),
        'Bad feature layout',
    )
    corrections = []
    for seed, name in zip(RECIPE['seeds'], ARMS[1:3], strict=True):
        rng = np.random.default_rng(seed)
        head.initial(rng)
        step = 0
        for _ in range(3):
            order = rng.permutation(len(train))
            for i in range(0, len(order), 64):
                step += 1
                r = json.loads(next(lines))
                need(
                    r['seed'] == seed
                    and r['step'] == step
                    and r['indices'] == order[i : i + 64].tolist()
                    and 0 <= r['loss'] < math.inf,
                    'Training trace drift',
                )
        with np.load(run / (name + '.npz'), allow_pickle=False) as fit:
            params = [fit['left'], fit['right']]
        need(
            [a.shape for a in params] == [(head.WIDTH, head.HIDDEN), (head.HIDDEN, 1)]
            and all(a.dtype == np.float32 and np.isfinite(a).all() for a in params),
            'Invalid fit',
        )
        corrections.append(head.forward(x, params)[1])
    need(next(lines, None) is None, 'Excess training')
    choices = head.decisions(base, *corrections)
    need(choices == read(run / 'choices.json'), 'Decision mismatch')
    ids, _, qs, _ = first.partition()
    need(qs == read(REQUESTS), 'Prompt drift')
    dev = first.development()
    scorer = legacy_scorer()
    rows = []
    changed = 0
    for i, (index, q, dual) in enumerate(
        zip(ids, qs, np.load(first.SCORES, allow_pickle=False), strict=True)
    ):
        task = dev[index][0]
        item = parse_options(q)
        n = len(item.texts)
        need(
            task['prompt'] == q and np.isfinite(base[i, :n]).all() and np.isneginf(base[i, n:]).all(),
            'Slot drift',
        )
        changed += int(np.argmax(dual[:2, :n].astype(float).mean(axis=0)) != choices['control'][i])
        rows.append(
            (task['source'], first.marks(task, item, scorer), {k: v[i] for k, v in choices.items()}, n)
        )
    groups = [
        summarize(group) for group in (rows, [r for r in rows if r[3] < 4], [r for r in rows if r[3] >= 4])
    ]
    need([g['tasks'] for g in groups] == [723, 446, 277], 'Unexpected partition')
    return dict(
        coverage=cov,
        device=info['device'],
        battery=cpu_reserve.audit(run, info, END),
        fit=info['fit'],
        all=groups[0],
        small=groups[1],
        many=groups[2],
        previous_changes=changed,
        advance=advance(*groups),
    )
