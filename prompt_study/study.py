"""Prepare, verify and grade the paired prompt study. Generation uses benchmark_eval.launch."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from benchmark_eval.audit import audit
from benchmark_eval.inspect import inspect_plan
from benchmark_eval.pilot import DEV, DEV_SHA256, MODEL, PROFILES, select
from benchmark_eval.prepare import ROOT, prepare
from benchmark_eval.settings import Settings
from benchmark_eval.storage import read_plan, sha, write
from benchmark_eval.tasks import grade, legacy_scorer, load_tasks
from slm.breadth import EVALUATION_SOURCE_FAMILY

from . import policy
from .policy import ARMS, assess, diagnostics, options, reference, render

CHECKPOINT = MODEL / 'checkpoint-0215720/model.safetensors'
CHECKPOINT_SHA256 = '00e4435ad8e3ed50a5a71951e76d6298f320ee6d76909b9d0b69b9c557eb3ba6'
PROFILE = Settings(backend='slm', context_tokens=1024, max_output_tokens=256, task_seconds=60).to_dict()
PILOT = ROOT / 'reports/reference-pilot-2026-12-28/aggregate.json'


def sample():
    if sha(DEV) != DEV_SHA256:
        raise ValueError('Development suite changed')
    tasks = [t for t in select(load_tasks(DEV)) if t['kind'] == 'legacy_proxy']
    if len(tasks) != 43 or any(t.get('system') for t in tasks):
        raise ValueError('Unexpected development sample')
    for task in tasks:
        reference(task)
    return tasks


def pairs(tasks):
    for i, task in enumerate(tasks):
        offset = i % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            yield task, arm


def suite(tasks):
    # External grading keeps exact prompts intact. The v2 runner pins the entire suite,
    # including grader digests. Nothing except the rendered prompt goes to the SLM.
    return dict(
        development_sha256=DEV_SHA256,
        policy_sha256=sha(policy.__file__),
        study_sha256=sha(__file__),
        general=[
            dict(id=arm + '/' + task['id'], source=task['source'], kind='external', prompt=render(task, arm))
            for task, arm in pairs(tasks)
        ],
    )


def prepare_study(run):
    tasks = sample()
    run.parent.mkdir(mode=0o700, parents=True, exist_ok=False)
    profile = run.parent / 'profile.json'
    questions = run.parent / 'suite.json'
    write(profile, PROFILE)
    write(questions, suite(tasks))
    result = prepare(profile, questions, run, model_dir=MODEL, checkpoint=CHECKPOINT)
    return check(run, result['plan_sha256'])


def check(run, digest, completed=False):
    plan, _ = read_plan(run, digest)
    tasks = sample()
    expected = suite(tasks)
    if (
        json.loads(Path(plan['suite']).read_bytes()) != expected
        or plan['settings'] != PROFILE
        or Path(plan['checkpoint']) != CHECKPOINT
        or plan['inputs'][str(CHECKPOINT)] != CHECKPOINT_SHA256
        or plan['tasks'] != len(expected['general'])
        or plan['preflight']['rejected']
        or plan['preflight']['output_reduced']
    ):
        raise ValueError('Study design, checkpoint or policy mismatch')
    if not completed:
        inspected = inspect_plan(run, digest)
        if not inspected['unused'] or not inspected['checked_inputs_valid']:
            raise ValueError('Plan already used or inputs changed')
    return dict(
        plan_sha256=digest,
        checkpoint_sha256=plan['inputs'][str(CHECKPOINT)],
        suite_sha256=plan['inputs'][plan['suite']],
        settings=PROFILE,
        inputs=len(plan['inputs']),
        preflight=plan['preflight'],
        arms=ARMS,
        tasks_per_arm=len(tasks),
        sources=len({t['source'] for t in tasks}),
        families=len({EVALUATION_SOURCE_FAMILY[t['source']] for t in tasks}),
        choice_tasks=sum(bool(options(t)) for t in tasks),
        **{k: v for k, v in expected.items() if k != 'general'},
    )


def journal(run, evidence):
    raw = (run / 'responses.jsonl').read_bytes()
    if hashlib.sha256(raw).hexdigest() != evidence['journal_sha256']:
        raise ValueError('Journal changed')
    return [json.loads(line) for line in raw.splitlines()]


def replay():
    """Verify published journal bytes and grades without requiring a historical Ollama installation."""
    pilot = json.loads(PILOT.read_bytes())
    base = ROOT / 'runs/dev-pilot-2026-12-28/ready'
    if sha(base / 'pilot.json') != pilot['suite_sha256'] or sha(DEV) != DEV_SHA256:
        raise ValueError('Pilot or development suite changed')
    tasks = load_tasks(base / 'pilot.json')
    if tasks != select(load_tasks(DEV)):
        raise ValueError('Pilot sample changed')
    scorer = legacy_scorer()
    report = {}
    for model in PROFILES:
        evidence = pilot['models'][model]
        plan, _ = read_plan(base / model, evidence['plan_sha256'])
        if plan['inputs'][plan['suite']] != pilot['suite_sha256']:
            raise ValueError('Different pilot suite')
        rows = journal(base / model, evidence)
        counts = Counter()
        changes = Counter()
        for task, row in zip(tasks, rows, strict=True):
            if (task['source'], task['id']) != (row['source'], row['id']):
                raise ValueError('Pilot identity mismatch')
            if grade(task, row['text'], scorer) != row['grade']:
                raise ValueError('Historical grade changed')
            if task['kind'] == 'external':
                continue
            metrics = assess(task, row['text'], scorer)
            counts.update(metrics)
            counts.update(scored=1, published_correct=row['grade']['correct'])
            if metrics['correct'] != row['grade']['correct']:
                changes[task['source']] += 1 if metrics['correct'] else -1
        report[model] = dict(counts=counts, change_by_source=changes)
    return report


def summarize(tasks, rows):
    scorer = legacy_scorer()
    totals = defaultdict(Counter)
    families = defaultdict(lambda: defaultdict(Counter))
    sources = defaultdict(lambda: defaultdict(Counter))
    outcomes = defaultdict(dict)
    for (task, arm), row in zip(pairs(tasks), rows, strict=True):
        source = task['source']
        if (row['source'], row['id']) != (source, arm + '/' + task['id']):
            raise ValueError('Unpaired response')
        size = row['generated_tokens']
        if (
            row['stop_reason'] not in {'eos', 'output_limit'}
            or row['allocation']['effective_output_tokens'] != 256
            or row['actual_prompt_tokens'] + size > 1024
            or not 0 <= size <= 256
            or (row['stop_reason'] == 'output_limit') != (size == 256)
        ):
            raise ValueError('Unexpected output allocation or stop')
        metrics = assess(task, row['text'], scorer)
        # Track the original native-answer scorer as a secondary diagnostic.
        metrics['native_correct'] = scorer(task['legacy'], row['text'])['correct']
        metrics.update(diagnostics(task, arm, row['text']))
        metrics.update(
            scored=1,
            cutoffs=row['stop_reason'] == 'output_limit',
            tokens=size,
            bare=metrics['extractable'] and not metrics['marked'],
        )
        for target in (totals[arm], families[arm][EVALUATION_SOURCE_FAMILY[source]], sources[arm][source]):
            target.update(metrics)
        outcomes[source, task['id']][arm] = metrics['correct']
    if len(outcomes) != len(tasks):
        raise ValueError('Repeated study task')
    comparisons = {}
    for a, b in combinations(ARMS, 2):
        counts = Counter((answers[a], answers[b]) for answers in outcomes.values())
        comparisons[a + '_vs_' + b] = dict(
            both_correct=counts[True, True],
            first_only=counts[True, False],
            second_only=counts[False, True],
            both_missed=counts[False, False],
        )
    return dict(totals=totals, by_family=families, by_source=sources, paired=comparisons)


def report(run, digest):
    design = check(run, digest, completed=True)
    result = audit(run, digest)
    if result['status'] != 'completed' or not result['generation_coverage_complete']:
        raise ValueError('Refusing to compare incomplete generation')
    evidence = dict(
        plan_sha256=digest, journal_sha256=json.loads((run / 'summary.json').read_bytes())['responses_sha256']
    )
    rows = journal(run, evidence)
    status = json.loads((run / 'status.json').read_bytes())
    conditions = json.loads((run / 'RUN_CONDITIONS.json').read_bytes())
    return dict(
        design=design,
        journal_sha256=evidence['journal_sha256'],
        started=status['started'],
        finished=status['heartbeat'],
        deadline=status['deadline'],
        monitoring=conditions['monitoring'],
        available_ram_bytes=conditions['available_ram'],
        **summarize(sample(), rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('replay')
    for action in ('prepare', 'check', 'report'):
        cmd = sub.add_parser(action)
        cmd.add_argument('--run', type=Path, required=True)
        if action != 'prepare':
            cmd.add_argument('--plan-sha256', required=True)
    args = parser.parse_args()
    if args.action == 'replay':
        result = replay()
    elif args.action == 'prepare':
        result = prepare_study(args.run.resolve())
    else:
        func = check if args.action == 'check' else report
        result = func(args.run.resolve(), args.plan_sha256)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
