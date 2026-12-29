"""Read-only replay of one complete blind comparison. No inference or individual answers."""

import json
from collections import Counter
from datetime import datetime
from statistics import median

from benchmark_eval.audit import audit as reference_audit
from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from screening.prepare import need
from tools.screen_report import pairs, read, resources

from . import exam_inventory, study_exam, study_transfer
from .challenge import generate
from .exam_keys import EXAM, KEY, PROTOCOL, SUITE, grade, interval, metrics
from .exam_reference import LIMIT, MODELS, verify
from .run import audit
from .study_exam import ARMS, RECIPE, TRAIN, rows

TRAIN_HASH = '1323f7dbf53efaf0559e5843ccbec645067e7a3a46e261c3991112ef748274c4'
SLM_HASH = '4be001e38fcae304c3df50197d7c573092e39c57e3695f690ea8b32c91d35e6d'
REFERENCE_HASH = '95716e395ac45666f07991a4fa1c07ea148e28f5c04c9ba8e88c4b739e8aa898'
CORRECTED_HASH = '284ff588ceb1a34e6bc72dfff6b9db00b4a1a8b7d0c75a4a3c70a88c6b905737'
SLM = ROOT / 'runs/exam-slm-2026-12-29'


def reference(name):
    metadata = {}
    if name == 'qwen4':
        digest, outer_deadline = exam_inventory.verify_current(CORRECTED_HASH)
        folder = exam_inventory.RUN
        budget = exam_inventory.LIMIT
        module = 'fastcycle.exam_inventory'
        arguments = ['worker', '--digest', CORRECTED_HASH, '--budget-seconds', str(budget)]
        prior = read(EXAM / name / 'summary.json')
        metadata = dict(
            closed_preflight=dict(
                plan_sha256=prior['plan_sha256'],
                error=prior['error'],
                attempted=prior['attempted'],
                deadline=read(EXAM / name / 'status.json')['deadline'],
            )
        )
    else:
        folder, digest = verify(name, REFERENCE_HASH)
        budget = LIMIT
        module = 'fastcycle.exam_reference'
        arguments = ['worker', name, '--digest', REFERENCE_HASH, '--budget-seconds', str(budget)]
    result = reference_audit(folder, digest)
    need(result['generation_coverage_complete'] and result['status'] == 'completed', 'Reference incomplete')
    t = read(folder / 'performance/reference/timings.json')
    need(
        t['mode'] == 'light'
        and t['status'] == 'completed'
        and not t['errors']
        and t['metadata']['module'] == module
        and t['metadata']['arguments'] == arguments,
        'Monitoring mismatch',
    )
    status = read(folder / 'status.json')
    start, end, deadline = (
        datetime.fromisoformat(status[k]).timestamp() for k in ('started', 'heartbeat', 'deadline')
    )
    need(
        start < end <= deadline
        and read(folder / 'AUTHORIZATION.json')['budget_seconds'] == budget
        and (name != 'qwen4' or deadline <= outer_deadline),
        'Reference time window',
    )
    resident = read(folder / 'residency.json')['models']
    need(
        len(resident) == 1
        and resident[0]['digest'] == MODELS[name]
        and resident[0]['context_length'] == 16384,
        'Wrong resident model',
    )
    outputs = []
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
        outputs.append(
            dict(
                text=r['text'],
                cutoff=r['stop_reason'] == 'output_limit',
                seconds=r['wall_seconds'],
                method='greedy',
            )
        )
    return outputs, dict(
        **metadata,
        plan_sha256=digest,
        model=MODELS[name],
        journal=sha(folder / 'responses.jsonl'),
        started=status['started'],
        finished=status['heartbeat'],
        seconds=round(end - start, 3),
        powerwatch=resources(start, end),
    )


def unlock(journals):
    need(
        set(journals) == set(ARMS) | set(MODELS) and all(len(v) == 520 for v in journals.values()),
        'Five complete arms required',
    )
    seal = read(EXAM / 'seal.json')
    need(
        sha(SUITE) == RECIPE['requests'] == seal['requests']
        and sha(PROTOCOL) == seal['protocol']
        and sha(KEY) == seal['key']
        and sha(ROOT / 'fastcycle/challenge.py') == seal['generator']
        and sha(ROOT / 'fastcycle/exam_keys.py') == seal['scorer'],
        'Seal changed',
    )
    secret = read(KEY)
    requests, keys = generate(secret['seed'])
    need(requests == read(SUITE) and keys == secret['answers'], 'Exam replay mismatch')
    return seal, keys


def diagnostics(keys, records, hits):
    """Describe response format and helper contributions without changing any score."""
    valid = correct_choice = 0
    method_hits = Counter()
    for key, row, hit in zip(keys, records, hits, strict=True):
        if hit:
            method_hits[row['method']] += 1
        if key['choices']:
            valid += any(
                grade(dict(key, value=option), row['text'], row['cutoff']) for option in key['choices']
            )
            correct_choice += hit
    need(correct_choice <= valid, 'Correct answer rejected as invalid')
    return dict(valid_choice_responses=valid, correct_by_method=method_hits)


def compare(keys, journals):
    result = {}
    hits = {
        name: [grade(k, r['text'], r['cutoff']) for k, r in zip(keys, records, strict=True)]
        for name, records in journals.items()
    }
    for name, records in journals.items():
        h = hits[name]
        by_format = {}
        for choice, label in [(True, 'choice'), (False, 'open')]:
            ix = [i for i, k in enumerate(keys) if bool(k['choices']) == choice]
            by_format[label] = dict(correct=sum(h[i] for i in ix), total=len(ix))
        result[name] = dict(
            **metrics(keys, h),
            **diagnostics(keys, records, h),
            by_format=by_format,
            cutoffs=sum(r['cutoff'] for r in records),
            methods=Counter(r['method'] for r in records),
            median_response_ms=round(1000 * median(r['seconds'] for r in records), 2),
            paired_vs_original=pairs(hits['original'], h),
            delta_percentage_points_95pct=interval(keys, hits['original'], h),
        )
    return result


def report():
    training = audit(study_transfer, TRAIN, TRAIN_HASH)
    need(training['endpoint']['weights'] == RECIPE['candidate'], 'Training mismatch')
    slm = audit(study_exam, SLM, SLM_HASH)
    journals = {arm: rows(SLM, arm, 520) for arm in ARMS}
    refs = {}
    for name in MODELS:
        journals[name], refs[name] = reference(name)
    seal, keys = unlock(journals)
    return dict(training=training, slm=slm, references=refs, seal=seal, exam=compare(keys, journals))


if __name__ == '__main__':
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
