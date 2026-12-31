"""Fixed lexical study with a hard source cap applied before task filtering."""

import json
from collections import Counter

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from screening.prepare import need

from . import bounded_pool as pool
from . import study_lexical as first

RUN = ROOT / 'runs/capped-2026-12-31'
RECIPE = dict(first.RECIPE, cap=pool.CAP, source_seed=pool.SEED)


def worker(phase):
    return 'fastcycle.capped_worker'


def inputs(run):
    return first.inputs(run) + [first.REPORTS / 'CAPPED_PROTOCOL.md', first.REPORTS / 'reservoir.json']


def prepare(run):
    first.gap.baseline()
    need(
        sha(first.SCORES) == first.read(first.MERGE)['models']['shared']['scores'] == RECIPE['scores'],
        'Stale shared logits',
    )
    ids, rest, prompts, _ = first.partition()
    need(len(ids) == 723 and len(rest) == 298, 'Choice route drift')
    held = {first.key(first.parse_options(q)) for q in prompts}
    excluded = Counter()
    retired = first.retired_panels.exclusions()
    blocked = first.learning_data.exclusions()
    totals = Counter()
    inventory = {}
    with (run / 'train.jsonl').open('x') as out:
        for record in first.training(pool.reservoir(inventory), retired, blocked, excluded):
            if first.key(first.parse_options(record['prompt'])) in held:
                excluded['dev_option_permutation'] += 1
                continue
            totals[record['source']] += 1
            out.write(json.dumps(record, ensure_ascii=False) + '\n')
    prior = first.read(first.REPORTS / 'reservoir.json')['source']
    need(
        set(inventory) == set(prior)
        and all(all(prior[src][k] == v for k, v in values.items()) for src, values in inventory.items()),
        'Source replay drift',
    )
    need(
        sum(totals.values()) > 10000 and len(totals) == 27 and max(totals.values()) <= pool.CAP,
        'Invalid sample',
    )
    write(run / 'requests.json', prompts)
    write(run / 'code.json', sorted(p.name for p in (ROOT / 'fastcycle').glob('*.py')))
    return dict(training=sum(totals.values()), by_source=totals, rejected=excluded, development=len(ids))


def report(run, plan, timings):
    counts = plan['coverage']['by_source']
    need(
        len(counts) == 27
        and max(counts.values()) <= pool.CAP
        and sum(counts.values()) == plan['coverage']['training'],
        'Cap drift',
    )
    return first.report(run, plan, timings)
