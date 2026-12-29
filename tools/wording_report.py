"""Read-only replay of the instruction study. Emit only aggregate measurements."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from benchmark_eval.tasks import legacy_scorer, load_tasks
from screening.prepare import DEV, MATH, need
from tools.screen_report import (
    decision,
    evaluate,
    macro,
    pairs,
    read,
    resources,
    timestamp,
    training,
)
from wording.design import DESIGN, HELD, PHASES, PRIOR, PUBLISHED, grade, tasks_for, variants
from wording.launch import validate


def replay(folder, style, tasks, scorer):
    """Read one complete journal, checking identity, terminal reason and grading."""
    meta = read(folder / (style + '.json'))
    data = (folder / (style + '.jsonl')).read_bytes()
    need(data.endswith(b'\n') and hashlib.sha256(data).hexdigest() == meta['journal'], 'Journal mismatch')
    need(meta['completed'] == len(tasks), 'Wrong answer count')
    sources = defaultdict(Counter)
    outcomes = []
    frequencies = defaultdict(Counter)
    wrong = defaultdict(Counter)
    for task, line in zip(tasks, data.splitlines(), strict=True):
        row = json.loads(line)
        source = task['source']
        need((source, task['id']) == (row['source'], row['id']), 'Unpaired question')
        n = row['tokens']
        need(type(n) is int and 0 <= n <= DESIGN['output'], 'Invalid token count')
        need(row['stop'] == ('token_limit' if n == DESIGN['output'] else 'special_token'), 'Invalid stop')
        metrics = grade(task, style, row, scorer)
        need(dict(metrics) == row['metrics'], 'Grading mismatch')
        if source in MATH:
            sources[source].update(metrics)
            answer = row['text'].strip()
            frequencies[source][answer] += 1
            if not metrics['correct']:
                wrong[source][answer] += 1
            outcomes.append(metrics['correct'])
            if style == 'original':
                sources[source]['native_correct'] += int(scorer(task['legacy'], row['text'])['correct'])
    totals = Counter()
    for source in sources.values():
        totals.update(source)
    # Descriptive only. Do not select a model by output diversity.
    concentration = {
        source: dict(
            distinct=len(counts),
            largest_identical_group=max(counts.values()),
            repeated_wrong=sum(n for text, n in wrong[source].items() if text and n > 1),
            largest_identical_wrong_group=max((n for text, n in wrong[source].items() if text), default=0),
        )
        for source, counts in frequencies.items()
    }
    return dict(
        by_source=sources,
        totals=totals,
        journal_sha256=meta['journal'],
        seconds=round(meta['seconds'], 3),
        exploratory_concentration=concentration,
    ), outcomes


def paired(first, second):
    return [int(a and b) for a, b in zip(first, second, strict=True)]


def joint(tasks, outcomes):
    first, second = (outcomes[k] for k in HELD)
    together = paired(first, second)
    counts = defaultdict(Counter)
    for task, a, b in zip(tasks, first, second, strict=True):
        counts[task['source']].update(
            questions=1,
            both=int(a and b),
            brief_only=int(a and not b),
            restricted_only=int(b and not a),
            neither=int(not a and not b),
        )
    return dict(correct_both=sum(together), questions=len(together), by_source=counts), together


def gate(fixed, varied):
    def total(arm, key):
        return sum(arm['math'][s]['totals'][key] for s in HELD)

    original0, original1 = fixed['original'], varied['original']
    delta = macro(original1['by_source']) - macro(original0['by_source'])
    both0, both1 = fixed['joint'], varied['joint']
    need(both0['questions'] == both1['questions'] == 128, 'Question counts differ')
    rules = dict(
        more_correct_both=both1['correct_both'] > both0['correct_both'],
        no_wording_regression=all(
            varied['math'][s]['totals']['correct'] >= fixed['math'][s]['totals']['correct'] for s in HELD
        ),
        no_extra_short_misses=total(varied, 'short_misses') <= total(fixed, 'short_misses'),
        no_extra_repetitive_cutoffs=total(varied, 'repetitive_cutoff') <= total(fixed, 'repetitive_cutoff'),
        original_math_preserved=original1['by_family']['mathematics']['correct']
        >= original0['by_family']['mathematics']['correct'],
        nonmath_within_one_point=delta >= Fraction(-1, 100),
    )
    return dict(
        **rules, nonmath_delta_pp=round(100 * float(delta), 4), eligible_for_replication=all(rules.values())
    )


def check_run(run, digest):
    validate(run, digest)
    state, auth = read(run / 'status.json'), read(run / 'authorization.json')
    need(
        state['status'] == 'completed'
        and state['phase'] == 'finished'
        and state['completed'] == PHASES
        and not (run / 'STOP').exists(),
        'Incomplete run',
    )
    need(
        auth['plan_sha256'] == digest and auth['explicit_start'] is True and auth['automatic_retry'] is False,
        'Wrong authorization',
    )
    start, finish = auth['start'], state['heartbeat']
    need(
        auth['budget_seconds'] == DESIGN['wall_seconds']
        and start < finish <= state['deadline'] == auth['deadline'] == start + auth['budget_seconds'],
        'Budget mismatch',
    )
    phases = {}
    previous = read(PRIOR / 'performance/B-train/timings.json')['metadata']['environment']
    for phase in PHASES:
        info = read(run / 'performance' / phase / 'timings.json')
        meta = info['metadata']
        train = phase == 'E-train'
        need(
            info['mode'] == 'light' and info['status'] == 'completed' and not info['errors'],
            'Light monitoring incomplete',
        )
        need(
            meta['module'] == ('screening.worker' if train else 'wording.worker')
            and meta['arguments'] == ['--run', str(run), '--phase', phase],
            'Wrong monitored phase',
        )
        need(meta['environment'] == previous, 'Execution environment changed')
        if train:
            need(info['observed_training_steps'] == DESIGN['steps'], 'Missing updates')
        phases[phase] = round(info['elapsed_seconds'], 3)
    return dict(
        plan_sha256=digest,
        started=timestamp(start),
        finished=timestamp(finish),
        deadline=timestamp(state['deadline']),
        seconds=round(finish - start, 3),
        available_gib=round(auth['available_bytes'] / 2**30, 2),
        powerwatch=resources(start, finish),
        light_phase_seconds=phases,
    )


def outcome(row):
    flags = row['metrics']
    if flags['correct']:
        return 'correct'
    if flags['repetitive_cutoff']:
        return 'repetitive_miss'
    return 'short_miss' if flags['short_misses'] else 'other_miss'


def transitions(journals):
    """Describe changes on the same questions after verifying all scores."""
    counts = defaultdict(Counter)
    additions = []
    gained = None
    for style in HELD:
        fixed, varied = journals[style]
        here = set()
        for a, b in zip(fixed, varied, strict=True):
            key = (b['source'], b['id'])
            need(key == (a['source'], a['id']), 'Mismatched journals')
            counts[outcome(a)][outcome(b)] += 1
            if b['metrics']['correct']:
                here.add(key)
        gained = here if gained is None else gained & here
    for source, item in sorted(gained):
        if all(
            any(r['source'] == source and r['id'] == item and r['metrics']['correct'] for r in journals[s][0])
            for s in HELD
        ):
            continue
        detail = {}
        for style in HELD:
            rows = [r for r in journals[style][1] if r['source'] == source]
            row = next(r for r in rows if r['id'] == item)
            matches = [r for r in rows if r['text'].strip() == row['text'].strip()]
            detail[style] = dict(
                tokens=row['tokens'],
                identical=len(matches),
                incorrect=sum(not r['metrics']['correct'] for r in matches),
            )
        additions.append(dict(source=source, frequency=detail))
    return dict(transitions=counts, new_joint_successes=additions)


def audit(run, digest):
    evidence = check_run(run, digest)
    published = read(PUBLISHED)['arms']
    tasks = load_tasks(DEV)
    math = tasks_for(tasks, 'revised')
    need(Counter(t['source'] for t in math) == {s: 32 for s in MATH}, 'Math coverage mismatch')
    scorer = legacy_scorer()
    arms = {}
    outcomes = {}
    generated = 0
    journals = defaultdict(list)
    for arm in DESIGN['arms']:
        previous = arm in DESIGN['controls']
        base = PRIOR if previous else run
        trained = published[arm]['training'] if previous else training(run, arm)
        need(
            trained['targets'] == published['A' if arm == 'A' else 'B']['training']['targets'],
            'Training target count drift',
        )
        original, all_answers = evaluate(base / arm, 'original', tasks, scorer)
        details = {}
        answers = {}
        for style in DESIGN['prompts']:
            new = style in variants(arm)
            group = tasks_for(tasks, style) if new else tasks
            folder = (run if new else PRIOR) / arm
            metrics, correct = replay(folder, style, group, scorer)
            need(
                len(correct) == len(math) and metrics['totals']['scored'] == 128, 'Math denominator mismatch'
            )
            if new:
                generated += len(group)
            else:
                need(
                    metrics['journal_sha256'] == published[arm][style]['journal_sha256'],
                    'Control journal changed',
                )
            if style in HELD and arm in 'BE':
                raw = (folder / (style + '.jsonl')).read_bytes()
                need(
                    hashlib.sha256(raw).hexdigest() == metrics['journal_sha256'],
                    'Journal changed during analysis',
                )
                journals[style].append([json.loads(line) for line in raw.splitlines()])
            details[style] = metrics
            answers[style] = correct
        counts, answers['both'] = joint(math, answers)
        answers['original_full'] = all_answers
        outcomes[arm] = answers
        arms[arm] = dict(training=trained, original=original, math=details, joint=counts)
    need(generated == 2165, 'Wrong number of new generations')
    comparisons = {
        arm: {key: pairs(values, outcomes['E'][key]) for key, values in outcomes[arm].items()} for arm in 'AB'
    }
    return dict(
        **evidence,
        new_generations=generated,
        exploratory_E_vs_B=transitions(journals),
        arms=arms,
        paired_E_vs=comparisons,
        primary_vs_B=gate(arms['B'], arms['E']),
        previous_screen_vs_A=decision(arms['A']['original'], arms['E']['original']),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.run.resolve(), args.plan_sha256), indent=2, sort_keys=True, allow_nan=False))
