"""Start one explicitly authorized evaluation through the light monitoring launcher."""

import argparse
import json
import sys
import uuid
from datetime import datetime
from pathlib import Path

from .storage import markers, read_plan


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    defaults = json.loads((root / 'run_defaults.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--start', action='store_true', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--budget-seconds', type=int, required=True)
    args = parser.parse_args(argv)
    run = args.run.resolve()
    if not 0 < args.budget_seconds < 365 * 86400:
        parser.error('Explicit positive wall budget required (less than one year)')
    if defaults['monitoring'] != 'light':
        parser.error('Expected light monitoring')
    try:
        plan, digest = read_plan(run, args.plan_sha256)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if markers(run) or plan.get('version') != 2:
        parser.error('Prepare an unused version 2 evaluation plan')

    from slm_perf import __main__ as monitoring
    from slm_perf import instrument

    instrument.MODULES.add('benchmark_eval.runner')
    monitoring.SUPERVISOR_MODULES.add('benchmark_eval.runner')
    session = datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8]
    output = run / 'performance' / session
    previous = sys.argv
    try:
        sys.argv = [
            'slm_perf',
            'run',
            '--mode',
            'light',
            '--output',
            str(output),
            '--warmup-steps',
            str(defaults['warmup_steps']),
            '--flush-seconds',
            str(defaults['flush_seconds']),
            '--detail-seconds',
            str(defaults['detail_seconds']),
            '--module',
            'benchmark_eval.runner',
            '--',
            '--run',
            str(run),
            '--start',
            '--plan-sha256',
            digest,
            '--budget-seconds',
            str(args.budget_seconds),
        ]
        monitoring.main()
    finally:
        sys.argv = previous


if __name__ == '__main__':
    main()
