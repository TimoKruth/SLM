"""Unlock the sealed groups only after every participating journal passes its audit."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from statistics import median

import numpy as np

from benchmark_eval.audit import audit as reference_audit
from benchmark_eval.storage import sha
from benchmark_eval.tasks import legacy_scorer
from screening.policy import score
from screening.prepare import need
from slm.breadth import EVALUATION_SOURCE_FAMILY
from tools.screen_report import pairs, read, resources

from . import study_replication as study
from .exam_reference import MODELS
from .replication_panel import KEY, PANEL, SUITE, collect, requests, task, verify_seal
from .replication_reference import CUTOFF, MODULE, SLM, verify_lock
from .run import audit


def reference(name, plan, digest, locked):
    folder = PANEL / name
    evidence = reference_audit(folder, plan['plan'])
    need(
        evidence['generation_coverage_complete'] and evidence['status'] == 'completed', 'Incomplete reference'
    )
    timing = read(folder / 'performance/reference/timings.json')
    need(
        timing['mode'] == 'light'
        and timing['status'] == 'completed'
        and not timing['errors']
        and timing['metadata']['module'] == MODULE
        and timing['metadata']['arguments'] == ['worker', name, '--digest', digest],
        'Monitoring mismatch',
    )
    status = read(folder / 'status.json')
    start, end, deadline = (
        datetime.fromisoformat(status[k]).timestamp() for k in ('started', 'heartbeat', 'deadline')
    )
    need(
        locked <= start < end <= deadline <= CUTOFF
        and read(folder / 'AUTHORIZATION.json')['budget_seconds'] == plan['seconds'],
        'Reference budget mismatch',
    )
    loaded = read(folder / 'residency.json')['models']
    need(
        len(loaded) == 1 and loaded[0]['digest'] == MODELS[name] and loaded[0]['context_length'] == 16384,
        'Reference model mismatch',
    )
    rows = []
    for line in (folder / 'responses.jsonl').read_bytes().splitlines():
        r = json.loads(line)
        raw = r['raw']
        need(
            raw['message']['content'] == r['text']
            and not r['thinking']
            and raw['done']
            and raw['done_reason'] in ('length', 'stop')
            and raw['eval_count'] == r['generated_tokens']
            and 0 <= r['generated_tokens'] <= 256
            and r['allocation']['effective_output_tokens'] == 256
            and r['stop_reason'] == ('output_limit' if raw['done_reason'] == 'length' else 'eos')
            and 0 <= r['wall_seconds'] < 240,
            'Bad reference response',
        )
        rows.append(
            dict(
                generated=r['text'],
                generated_tokens=r['generated_tokens'],
                seconds=r['wall_seconds'],
                stop_reason=r['stop_reason'],
                method='greedy',
            )
        )
    return rows, dict(
        plan=plan['plan'],
        model=MODELS[name],
        journal=sha(folder / 'responses.jsonl'),
        started=status['started'],
        finished=status['heartbeat'],
        seconds=round(end - start, 3),
        powerwatch=resources(start, end),
    )


def unlock(index, outputs, seal):
    need(
        set(outputs) == set(study.ARMS) | set(index['references'])
        and all(len(rows) == seal['coverage']['items'] for rows in outputs.values()),
        'Missing complete passes',
    )
    key = read(KEY)
    rows, coverage = collect(key['seed'])
    need(
        rows == key['records'] and coverage == seal['coverage'] and requests(rows) == read(SUITE),
        'Panel reconstruction failed',
    )
    return rows


def interval(rows, first, second):
    need(len(rows) == len(first) == len(second) > 0, 'Unpaired scores')
    rng = np.random.default_rng(30122029)
    delta = np.array(second) - np.array(first)
    draws = np.zeros(10000)
    for name in sorted({r['source'] for r in rows}):
        d = delta[[r['source'] == name for r in rows]]
        draws += rng.choice(d, (len(draws), len(d))).sum(axis=1)
    return np.round(np.percentile(draws * 100 / len(rows), [2.5, 97.5]), 3).tolist()


def compare(records, outputs):
    scorer = legacy_scorer()
    hits = {}
    metrics = {}
    for arm, rows in outputs.items():
        by_source = defaultdict(Counter)
        by_family = defaultdict(Counter)
        by_route = defaultdict(Counter)
        correct = []
        cutoffs = 0
        for record, r, route in zip(records, rows, outputs['routed'], strict=True):
            cutoff = r['stop_reason'] in ('token_limit', 'output_limit')
            cutoffs += int(cutoff)
            stats = score(
                task(record),
                'original',
                dict(text=r['generated'], tokens=r['generated_tokens'], stop=r['stop_reason']),
                scorer,
            )
            hit = int(not cutoff and stats['correct'])
            correct.append(hit)
            source = record['source']
            for counter in (
                by_source[source],
                by_family[EVALUATION_SOURCE_FAMILY[source]],
                by_route[route['method']],
            ):
                counter.update(tasks=1, correct=hit)
        hits[arm] = correct
        metrics[arm] = dict(
            correct=sum(correct),
            tasks=len(correct),
            cutoffs=cutoffs,
            by_source=by_source,
            by_family=by_family,
            by_route=by_route,
            median_answer_ms=round(1000 * median(r['seconds'] for r in rows), 3),
        )
    paired = {}
    for a, b in [
        ('likelihood', 'routed'),
        ('original', 'direct'),
        ('original', 'routed'),
        ('direct', 'routed'),
        *[('routed', name) for name in MODELS if name in outputs],
    ]:
        paired[b + '_vs_' + a] = dict(
            **pairs(hits[a], hits[b]), delta_pp_95pct=interval(records, hits[a], hits[b])
        )
    return dict(metrics=metrics, paired=paired)


def report(digest):
    index = verify_lock(digest)
    seal = verify_seal(index['seal'])
    slm = audit(study, SLM, index['slm'])
    need(
        index['locked']
        <= read(SLM / 'authorization.json')['start']
        < read(SLM / 'status.json')['heartbeat']
        <= CUTOFF,
        'Wrong SLM window',
    )
    outputs = study.predictions(SLM)
    refs = {}
    for name, plan in index['references'].items():
        outputs[name], refs[name] = reference(name, plan, digest, index['locked'])
    records = unlock(index, outputs, seal)
    return dict(
        participants=digest,
        seal=index['seal'],
        coverage=seal['coverage'],
        slm=slm,
        references=refs,
        **compare(records, outputs),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--digest', required=True)
    print(json.dumps(report(parser.parse_args().digest), indent=2, sort_keys=True, allow_nan=False))
