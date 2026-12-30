"""One future-group comparison with all policies frozen before the draw."""

import secrets
from types import SimpleNamespace

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import legacy_scorer
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import evening_panel as panel
from . import study_merge as merge
from .joint_inference import method
from .replication_panel import PREVIOUS, SUITE, task
from .run import inputs as freeze
from .study_blind import delta
from .study_compact import outputs
from .study_joint import parent

REPORTS = merge.first.REPORTS
RUN = ROOT / 'runs/merge-2026-12-30'
PUBLISHED = REPORTS / 'merge.json'
RECIPE = dict(
    seconds=600, phases=['evening'], end=merge.first.END, quota=panel.QUOTA, base=merge.first.gap.BASE
)


def worker(phase):
    return 'fastcycle.evening_worker'


def policies():
    report = read(PUBLISHED)
    selected = merge.choose(report['metrics'])
    need(selected == report['selection'], 'Selection drift')
    return {'control': 'shared-dual', 'candidate': selected['policy']}


def weights(policy):
    key = policy.split('-')[0]
    return merge.first.gap.WEIGHTS if key == 'shared' else RUN / key / 'model.safetensors'


def fixed(run):
    return merge.inputs(RUN) + [
        PUBLISHED,
        REPORTS / 'PANEL_PROTOCOL.md',
        RUN / 'plan.json',
        RUN / 'status.json',
        RUN / 'results.json',
        panel.GAP,
        SUITE,
        PREVIOUS,
        ROOT / 'runs/blind-2026-12-30/requests.json',
        *(
            ROOT / 'fastcycle' / f'{k}.py'
            for k in ('study_merge', 'evening_panel', 'gap_panel', 'evening_worker')
        ),
        *(weights(k) for k in policies().values()),
    ]


def inputs(run):
    return fixed(run) + [run / 'requests.json', run / 'freeze.json']


def prepare(run):
    need(
        read(RUN / 'status.json')['status'] == 'completed' and not (RUN / 'STOP').exists(),
        'Missing selection',
    )
    report = read(PUBLISHED)
    need(
        report['plan_sha256'] == sha(RUN / 'plan.json') and read(RUN / 'results.json') == report['models'],
        'Inconsistent endpoint',
    )
    config = policies()
    for policy in config.values():
        key = policy.split('-')[0]
        need(sha(weights(policy)) == report['models'][key]['weights'], 'Wrong weights')
    lock = freeze(SimpleNamespace(__file__=__file__, inputs=fixed), run)
    write(run / 'freeze.json', lock)
    seed = secrets.token_hex(32)
    rows, draw = panel.collect(seed)
    key = run / 'sealed.json'
    write(key, dict(seed=seed, records=rows))
    write(run / 'requests.json', [row['prompt'] for row in rows])
    need(lock == freeze(SimpleNamespace(__file__=__file__, inputs=fixed), run), 'Input drift during draw')
    return dict(policies=config, draw=draw, key=sha(key), selection=report['selection'])


def partition(tok, questions):
    routes = [method(tok, q) for q in questions]
    ids = [i for i, k in enumerate(routes) if k == 'option']
    rest = [i for i, k in enumerate(routes) if k != 'option']
    return ids, rest, [questions[i] for i in ids], [questions[i] for i in rest]


def check_journals(run, questions, tok, meta):
    ids, rest, choices, other = partition(tok, questions)
    need(set(meta) == set(policies()) and ids and rest, 'Incomplete passes')
    passes = {}
    for name, policy in policies().items():
        _, mode = policy.split('-')
        info = meta[name]
        path = run / name / 'scores.npy'
        need(
            info['weights'] == sha(weights(policy))
            and info['policy'] == policy
            and sha(path) == info['scores']
            and info['seconds'] > 0
            and info['peak_mib'] > 0,
            'Prediction drift',
        )
        texts, n = merge.choice.analyze(choices, np.load(path, allow_pickle=False), mode)[mode]
        need(n == info['evaluations'], 'Choice count drift')
        free, _ = outputs(run / name / 'other.jsonl', len(other), info['other'])
        rows = [None] * len(questions)
        for i, r in zip(rest, free, strict=True):
            need(r['method'] == method(tok, questions[i]), 'Unexpected route')
            rows[i] = r
        for i, text in zip(ids, texts, strict=True):
            tokens = len(tok.encode(text).ids)
            need(0 < tokens <= 256, 'Invalid answer')
            rows[i] = dict(method='option', generated=text, generated_tokens=tokens, stop_reason='complete')
        passes[name] = rows
    return passes


def report(run, plan, timings):
    need(read(run / 'status.json')['deadline'] <= merge.first.END, 'Past deadline')
    frozen = read(run / 'freeze.json')
    need(
        frozen
        == {
            k: v
            for k, v in plan['inputs'].items()
            if k not in {str(run / 'requests.json'), str(run / 'freeze.json')}
        },
        'Post-selection drift',
    )
    meta = read(run / 'journals.json')
    questions = read(run / 'requests.json')
    passes = check_journals(run, questions, load_tokenizer(parent()), meta)
    key = run / 'sealed.json'
    need(sha(key) == plan['coverage']['key'], 'Changed key')
    held = read(key)
    rows, draw = panel.collect(held['seed'])
    need(
        rows == held['records']
        and draw == plan['coverage']['draw']
        and questions == [r['prompt'] for r in rows],
        'Could not reproduce panel',
    )
    dev = [(task(r), None) for r in rows]
    metrics = {}
    hits = {}
    scorer = legacy_scorer()
    for name, records in passes.items():
        metrics[name], hits[name] = merge.summarize(dev, records, scorer)
    sources = [r['source'] for r in rows]

    def pair(indices):
        return delta(*[[x[i] for i in indices] for x in (sources, hits['control'], hits['candidate'])])

    route = [r['method'] for r in passes['control']]
    return dict(
        coverage=draw,
        models=meta,
        metrics=metrics,
        selection=plan['coverage']['selection'],
        paired=pair(range(len(rows))),
        by_route={k: pair([i for i, r in enumerate(route) if r == k]) for k in sorted(set(route))},
    )
