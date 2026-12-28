"""Check a prepared evaluation snapshot without starting processes or loading models."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .prepare import verify_plan
from .settings import Settings
from .storage import markers, read_plan, sha
from .tasks import load_tasks


def inspect_plan(run, expected_hash=None, verify_model_blobs=False):
    run = Path(run).expanduser().resolve()
    plan, digest = read_plan(run)
    Settings(**plan['settings'])
    issues = []
    if expected_hash is not None and digest != expected_hash:
        issues.append(dict(path=str(run / 'plan.json'), issue='plan_hash_mismatch'))
    blobs = plan.get('model_blobs', {})
    if not isinstance(plan['inputs'], dict) or not isinstance(blobs, dict):
        raise ValueError('Expected input and model digest mappings')
    inputs = dict(plan['inputs'])
    if verify_model_blobs:
        inputs.update(blobs)
    for filename, expected in inputs.items():
        try:
            if sha(filename) != expected:
                issues.append(dict(path=filename, issue='hash_mismatch'))
        except OSError as exc:
            issues.append(dict(path=filename, issue='unreadable', detail=str(exc)))
    try:
        tasks = load_tasks(plan['suite'])
        if len(tasks) != plan['tasks']:
            issues.append(dict(path=plan['suite'], issue='task_count_mismatch'))
        counts = dict(Counter(task['source'] for task in tasks))
        if plan.get('source_counts', counts) != counts:
            issues.append(dict(path=plan['suite'], issue='source_count_mismatch'))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        issues.append(dict(path=plan['suite'], issue='invalid_suite', detail=str(exc)))
    if not issues:
        try:
            verify_plan(plan)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            issues.append(dict(issue='invalid_plan', detail=str(exc)))
    found = markers(run)
    return dict(
        plan_sha256=digest,
        settings=plan['settings'],
        tasks=plan['tasks'],
        preflight=plan.get('preflight'),
        issues=issues,
        inputs_checked=len(inputs),
        checked_inputs_valid=not issues,
        unused=not found,
        run_markers=found,
        model_blobs_checked=len(blobs) if verify_model_blobs else 0,
        model_blobs_unchecked=0 if verify_model_blobs else len(blobs),
        runtime_admission_checked=False,
        inference_started=False,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--plan-sha256', help='Also verify the previously recorded plan hash')
    parser.add_argument(
        '--verify-model-blobs',
        action='store_true',
        help='Read and hash all Ollama weights; may take several minutes',
    )
    args = parser.parse_args(argv)
    try:
        result = inspect_plan(args.run, args.plan_sha256, args.verify_model_blobs)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps(dict(error=str(exc), inference_started=False), indent=2))
        return 2
    print(json.dumps(result, indent=2))
    return 0 if result['checked_inputs_valid'] and result['unused'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
