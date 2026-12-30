"""Audit all six private journals before opening the key. Emit aggregate data only."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from statistics import median

from benchmark_eval.audit import audit as reference_audit
from benchmark_eval.storage import sha
from benchmark_eval.tasks import legacy_scorer
from screening.policy import score
from screening.prepare import need
from slm.breadth import EVALUATION_SOURCE_FAMILY
from tools.screen_report import read, resources

from . import gap
from . import study_gap as study
from .exam_reference import MODELS
from .gap_panel import collect
from .gap_reference import BUDGETS, MODULE, SUITE, verify_lock
from .replication_panel import requests, task
from .run import audit
from .study_blind import delta
from .study_gap import ARMS, PANEL, SLM


def reference(name, item, digest, locked):
    folder = PANEL / name
    evidence = reference_audit(folder, item['plan'])
    timing = read(folder / 'performance/reference/timings.json')
    status = read(folder / 'status.json')
    start, end, deadline = (
        datetime.fromisoformat(status[k]).timestamp() for k in ('started', 'heartbeat', 'deadline')
    )
    resident = read(folder / 'residency.json')['models']
    need(
        evidence['generation_coverage_complete']
        and evidence['status'] == 'completed'
        and timing['mode'] == 'light'
        and timing['status'] == 'completed'
        and not timing['errors']
        and timing['metadata']['module'] == MODULE
        and timing['metadata']['arguments'] == ['worker', name, '--digest', digest]
        and locked <= start < end <= deadline <= gap.END
        and read(folder / 'AUTHORIZATION.json')['budget_seconds'] == item['seconds']
        and len(resident) == 1
        and resident[0]['digest'] == MODELS[name]
        and resident[0]['context_length'] == 16384,
        'Incomplete or invalid reference',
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
        plan=item['plan'],
        model=MODELS[name],
        journal=sha(folder / 'responses.jsonl'),
        started=status['started'],
        finished=status['heartbeat'],
        seconds=round(end - start, 3),
        powerwatch=resources(start, end),
    )


def unlock(outputs, coverage):
    need(
        set(outputs) == set(ARMS) | set(BUDGETS)
        and all(len(rows) == coverage['draw']['items'] for rows in outputs.values()),
        'Missing complete passes',
    )
    key = SLM / 'sealed/records.json'
    need(sha(key) == coverage['key'], 'Key drift')
    held = read(key)
    rows, draw = collect(held['seed'])
    need(
        rows == held['records'] and draw == coverage['draw'] and requests(rows) == read(SUITE),
        'Panel reconstruction failed',
    )
    return rows


def compare(rows, outputs):
    scorer = legacy_scorer()
    hits = {}
    metrics = {}
    for name, results in outputs.items():
        hits[name] = []
        sources, families, routes = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
        total = Counter()
        for row, r, base in zip(rows, results, outputs['base'], strict=True):
            raw = dict(text=r['generated'], tokens=r['generated_tokens'], stop=r['stop_reason'])
            stats = score(task(row), 'original', raw, scorer)
            cutoff = raw['stop'] in ('token_limit', 'output_limit')
            hit = int(not cutoff and stats['correct'])
            hits[name].append(hit)
            src = row['source']
            for counter in (
                total,
                sources[src],
                families[EVALUATION_SOURCE_FAMILY[src]],
                routes[base['method']],
            ):
                counter.update(tasks=1, correct=hit, cutoffs=int(cutoff), empty=int(not raw['text'].strip()))
        metrics[name] = dict(
            **total,
            by_source=sources,
            by_family=families,
            by_route=routes,
            median_answer_ms=round(1000 * median(r['seconds'] for r in results), 3),
            answer_seconds=round(sum(r['seconds'] for r in results), 3),
        )
        if name in ARMS:
            metrics[name]['median_first_ms'] = round(
                1000 * median(r['first_token_seconds'] for r in results), 3
            )
    comparisons = [('base', 'primary'), ('primary', 'gate'), ('primary', 'assisted')]
    comparisons.extend((a, b) for a in ARMS for b in BUDGETS)
    paired = {b + '_vs_' + a: delta([r['source'] for r in rows], hits[a], hits[b]) for a, b in comparisons}
    return dict(metrics=metrics, paired=paired)


def report(digest):
    index = verify_lock(digest)
    slm = audit(study, SLM, index['slm'])
    need(gap.START <= index['locked'] <= read(SLM / 'authorization.json')['start'], 'Invalid freeze time')
    outputs, _ = study.predictions(SLM)
    refs = {}
    for name, item in index['references'].items():
        outputs[name], refs[name] = reference(name, item, digest, index['locked'])
    rows = unlock(outputs, slm['coverage'])
    return dict(lock=digest, slm=slm, references=refs, **compare(rows, outputs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--digest', required=True)
    print(json.dumps(report(parser.parse_args().digest), indent=2, sort_keys=True, allow_nan=False))
