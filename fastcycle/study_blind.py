"""One sealed, development-pool replication for the two changed routes."""

import secrets
import sys
from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import legacy_scorer
from screening.policy import score
from screening.prepare import need
from slm.artifacts import load_tokenizer
from slm.breadth import EVALUATION_SOURCE_FAMILY
from tools.screen_report import pairs, read

from . import study_composition as composition
from .adapter_panel import PREVIOUS, SUITE, collect
from .joint_inference import method
from .options import parse_options
from .replication_panel import task
from .study_compact import outputs
from .study_joint import parent

ARMS = ['fp32-base', *composition.ARMS]
RECIPE = dict(seconds=600, phases=['blind'], arms=ARMS, depth=4, max_batch=8, limit=256, resamples=10000)
PROTOCOL = composition.REPORTS / 'LOCKED_ADAPTERS.md'


def worker(phase):
    return 'fastcycle.blind_worker'


def fixed(run):
    return (
        composition.inputs(run)
        + [
            ROOT / 'fastcycle' / (name + '.py')
            for name in (
                'adapter_panel',
                'blind_worker',
                'study_composition',
                'replication_panel',
                'study_fallback',
            )
        ]
        + [PREVIOUS, SUITE, PROTOCOL]
    )


def inputs(run):
    return fixed(run) + [run / 'requests.json', run / 'lock.json']


def prepare(run):
    from .run import inputs as freeze

    coverage = composition.prepare(run)
    paths = {str(run / 'requests.json'), str(run / 'lock.json')}
    # Freeze the code, original data and model endpoints before using system entropy.
    lock = freeze(SimpleNamespace(__file__=__file__, inputs=fixed), run)
    need(paths.isdisjoint(lock), 'Invalid lock inputs')
    write(run / 'lock.json', lock)
    seed = secrets.token_hex(32)
    rows, draw = collect(seed)
    folder = run / 'sealed'
    folder.mkdir(mode=0o700)
    write(folder / 'records.json', dict(seed=seed, records=rows))
    write(run / 'requests.json', [r['prompt'] for r in rows])
    after = freeze(sys.modules[__name__], run)
    need({k: v for k, v in after.items() if k not in paths} == lock, 'Inputs changed during draw')
    return dict(
        modes=coverage['modes'], adapters=coverage['adapters'], draw=draw, key=sha(folder / 'records.json')
    )


def validate_outputs(prompts, records, tok):
    need(
        set(records) == set(ARMS) and all(len(r) == len(prompts) > 0 for r in records.values()),
        'Missing complete passes',
    )
    for i, prompt in enumerate(prompts):
        route = method(tok, prompt)
        need(route in ('option', 'causal'), 'Unexpected route')
        for arm in ARMS:
            row = records[arm][i]
            need(
                row['method'] == route
                and row['stop_reason']
                == ('token_limit' if route == 'causal' and row['generated_tokens'] == 256 else 'complete'),
                'Invalid route or stop',
            )
            if route == 'option':
                need(
                    row['generated'] in parse_options(prompt).answers
                    and len(tok.encode(row['generated']).ids) == row['generated_tokens'],
                    'Invalid selection',
                )
        for a, b, unchanged in [
            ('fp32-base', 'fp32-short', 'option'),
            ('fp32-short', 'fp32-both', 'causal'),
            ('int8-short', 'int8-both', 'causal'),
        ]:
            if route == unchanged:
                need(records[a][i] == records[b][i], 'Unintended route change')


def unlock(run, plan, prompts, records, tok):
    validate_outputs(prompts, records, tok)
    key = run / 'sealed/records.json'
    need(sha(key) == plan['coverage']['key'], 'Key drift')
    held = read(key)
    rows, coverage = collect(held['seed'])
    need(
        rows == held['records']
        and coverage == plan['coverage']['draw']
        and prompts == [r['prompt'] for r in rows],
        'Panel reconstruction failed',
    )
    return rows


def delta(strata, base, new):
    need(len(strata) == len(base) == len(new) > 0, 'Unpaired scores')
    rng = np.random.default_rng(30122033)
    gap = np.array(new, dtype=int) - np.array(base, dtype=int)
    draws = np.zeros(RECIPE['resamples'])
    for key in sorted(set(strata)):
        values = gap[[s == key for s in strata]]
        draws += rng.choice(values, (len(draws), len(values))).sum(axis=1)
    return dict(
        tasks=len(base),
        baseline=sum(base),
        candidate=sum(new),
        delta_pp=round(100 * float(gap.mean()), 3),
        interval_pp=np.round(np.percentile(draws * 100 / len(base), [2.5, 97.5]), 3).tolist(),
        **pairs(base, new),
    )


def analyze(rows, records):
    scorer = legacy_scorer()
    hits = {}
    metrics = {}
    strata = [(r['source'], out['method']) for r, out in zip(rows, records['fp32-base'], strict=True)]
    for arm, answers in records.items():
        by_source = defaultdict(Counter)
        by_method = defaultdict(Counter)
        by_family = defaultdict(Counter)
        hits[arm] = []
        for r, out in zip(rows, answers, strict=True):
            raw = dict(text=out['generated'], tokens=out['generated_tokens'], stop=out['stop_reason'])
            result = score(task(r), 'original', raw, scorer)
            cutoff = raw['stop'] == 'token_limit'
            correct = int(not cutoff and result['correct'])
            hits[arm].append(correct)
            source = r['source']
            for counter in (
                by_source[source],
                by_family[EVALUATION_SOURCE_FAMILY[source]],
                by_method[out['method']],
            ):
                counter.update(tasks=1, correct=correct, cutoffs=int(cutoff), tokens=raw['tokens'])
        metrics[arm] = dict(
            tasks=len(rows),
            correct=sum(hits[arm]),
            by_source=by_source,
            by_method=by_method,
            by_family=by_family,
        )

    def contrast(first, second, method=None, math=False):
        mask = [
            i
            for i, (s, m) in enumerate(strata)
            if (not method or m == method) and (not math or s in ('gsm8k', 'math', 'tabmwp'))
        ]
        return delta(
            [strata[i] for i in mask], [hits[first][i] for i in mask], [hits[second][i] for i in mask]
        )

    comparisons = dict(
        primary_short=contrast('fp32-base', 'fp32-short', 'causal'),
        choice=contrast('fp32-short', 'fp32-both', 'option'),
        math_short=contrast('fp32-base', 'fp32-short', 'causal', True),
        int8_short=contrast('fp32-short', 'int8-short'),
        int8_both=contrast('fp32-both', 'int8-both'),
    )
    return dict(metrics=metrics, paired=comparisons)


def report(run, plan, timings):
    lock = read(run / 'lock.json')
    need(
        lock
        == {
            k: v
            for k, v in plan['inputs'].items()
            if k not in {str(run / 'requests.json'), str(run / 'lock.json')}
        },
        'Freeze mismatch',
    )
    prompts = read(run / 'requests.json')
    journals = read(run / 'journals.json')
    need(
        set(journals) == set(ARMS) and len(prompts) == plan['coverage']['draw']['items'], 'Incomplete passes'
    )
    records = {}
    seconds = {}
    for arm in ARMS:
        records[arm], elapsed = outputs(run / (arm + '.jsonl'), len(prompts), journals[arm])
        seconds[arm] = round(elapsed, 4)
    rows = unlock(run, plan, prompts, records, load_tokenizer(parent()))
    return dict(
        coverage=plan['coverage'], journals=journals, answer_seconds=seconds, **analyze(rows, records)
    )
