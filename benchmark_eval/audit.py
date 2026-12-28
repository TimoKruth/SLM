"""Verify terminal evaluation evidence without displaying answers or running inference."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

from .prepare import verify_plan
from .results import compact, markdown, score_response, summarize
from .storage import read_plan
from .tasks import legacy_scorer


def audit(run, expected_hash):
    run = Path(run).resolve()
    plan, digest = read_plan(run, expected_hash)
    authorization = json.loads((run / 'AUTHORIZATION.json').read_bytes())
    status = json.loads((run / 'status.json').read_bytes())
    if authorization['plan_sha256'] != digest or authorization['explicit_start'] is not True:
        raise ValueError('Recorded authorization does not match the plan')
    budget = authorization['budget_seconds']
    if (
        type(budget) is not int
        or not 0 < budget < 365 * 86400
        or authorization['no_automatic_retry'] is not True
        or authorization['authorized_at'] != status['started']
        or authorization['deadline'] != status['deadline']
        or abs(
            datetime.fromisoformat(status['deadline']).timestamp()
            - datetime.fromisoformat(status['started']).timestamp()
            - budget
        )
        > 1
    ):
        raise ValueError('Recorded time window conflicts with authorization')
    if status['status'] not in {'completed', 'paused'} or status['phase'] != 'finished':
        raise ValueError('A terminal status is required')
    completed = status['status'] == 'completed'
    if (run / 'STOP').exists() == completed:
        raise ValueError('STOP marker conflicts with terminal state')
    tasks = verify_plan(plan)
    scorer = legacy_scorer() if any(t['kind'] == 'legacy_proxy' for t in tasks) else None
    rows = []
    journal = hashlib.sha256()
    path = run / 'responses.jsonl'
    if path.exists() or completed or status['completed_tasks']:
        with path.open('rb') as stream:
            for index, line in enumerate(stream):
                if not line.endswith(b'\n') or index >= len(tasks):
                    raise ValueError(f'Unexpected or truncated record at index {index}')
                journal.update(line)
                task = tasks[index]
                row = json.loads(line)
                if (row['index'], row['source'], row['id']) != (index, task['source'], task['id']):
                    raise ValueError(f'Task identity mismatch at index {index}')
                if row['grade'] != score_response(task, row, scorer):
                    raise ValueError(f'Grade mismatch at index {index}')
                rows.append(compact(row))
    if (
        status['completed_tasks'] != len(rows)
        or status['total_tasks'] != len(tasks)
        or (completed and len(rows) != len(tasks))
    ):
        raise ValueError('Task counts conflict with terminal state')
    summary = summarize(plan, rows, 'completed' if completed else 'incomplete', status.get('error'))
    summary.update(plan_sha256=digest, responses_sha256=journal.hexdigest())
    if (
        completed
        and status.get('generation_coverage_complete') is not summary['generation_coverage_complete']
    ):
        raise ValueError('Coverage conflicts with terminal state')
    if json.loads((run / 'summary.json').read_bytes()) != summary:
        raise ValueError('Summary or response digest mismatch')
    if (run / 'REPORT.md').read_text() != markdown(summary):
        raise ValueError('Report differs from recorded metrics')
    return dict(
        consistent=True,
        status=status['status'],
        verified_responses=len(rows),
        selected=len(tasks),
        generation_coverage_complete=summary['generation_coverage_complete'],
        inference_started=False,
        model_blobs_checked=False,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--plan-sha256', required=True)
    args = parser.parse_args(argv)
    try:
        result = audit(args.run, args.plan_sha256)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(json.dumps(dict(consistent=False, error=str(exc), inference_started=False)))
        return 2
    print(json.dumps(result, indent=2))
    return 0 if result['generation_coverage_complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
