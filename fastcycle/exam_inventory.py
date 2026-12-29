"""Reconcile a stale local capability snapshot before the first Qwen 4 request."""

import argparse
import http.client
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from benchmark_eval.audit import audit
from benchmark_eval.ollama_inventory import check_runtime_metadata
from benchmark_eval.prepare import ROOT, prepare
from benchmark_eval.storage import markers, read_plan, sha, write
from screening.prepare import need
from tools.screen_report import read

from .exam_reference import EXAM, MODELS, SUITE, Reference, admission, profile, verify

ORIGINAL = '95716e395ac45666f07991a4fa1c07ea148e28f5c04c9ba8e88c4b739e8aa898'
RUN = EXAM / 'qwen4-current'
INDEX = EXAM / 'correction.json'
LIMIT = 2400


def reconcile():
    folder, digest = verify('qwen4', ORIGINAL)
    prior = audit(folder, digest)
    status = read(folder / 'status.json')
    need(
        prior['status'] == 'paused'
        and prior['verified_responses'] == 0
        and status['error'] == 'Runtime metadata changed: thinking'
        and not (folder / 'responses.jsonl').exists(),
        'Not a zero-request preflight',
    )
    need(
        sha(folder / 'status.json') == '454a979461e717c93d116b6cd9ea580a20fc253ac96870c793edc075bf5b8094'
        and sha(folder / 'ollama.log') == 'df38e528d7d7090acf21e38084a3e9af66160ee303c0c482df4435a4d0090e16',
        'Preflight changed',
    )
    return read_plan(folder, digest)[0], status['deadline']


def pins():
    return dict(
        code=sha(__file__), decision=sha(ROOT / 'reports/transfer-2026-12-29/INVENTORY.md'), seconds=LIMIT
    )


def validate_change(old, new):
    need(
        old['thinking'] == dict(default='high', values=[False, 'low', 'medium', 'high', 'xhigh', 'max'])
        and new['thinking'] == dict(default='high', values=[False, 'off', 'low', 'high', 'xhigh']),
        'Unexpected modes',
    )
    check_runtime_metadata(dict(old, thinking=new['thinking']), new)


def capture():
    old, deadline = reconcile()
    admission()
    conn = http.client.HTTPConnection('127.0.0.1', 11434, timeout=10)
    try:
        conn.request('POST', '/api/show', json.dumps(dict(model=profile('qwen4')['model'])))
        response = conn.getresponse()
        need(response.status == 200, 'Inventory unavailable')
        meta = json.loads(response.read())
    finally:
        conn.close()
    validate_change(read(Path(old['metadata'])), meta)
    metadata = EXAM / 'qwen4-current-metadata.json'
    need(not metadata.exists() and not INDEX.exists() and not RUN.exists(), 'Already captured')
    write(metadata, meta)
    info = prepare(old['profile'], SUITE, RUN, metadata=metadata)
    write(INDEX, dict(**pins(), plan=info['plan_sha256'], deadline=deadline))
    print(sha(INDEX))


def verify_current(digest):
    old, deadline = reconcile()
    need(sha(INDEX) == digest, 'Incorrect index')
    index = read(INDEX)
    need(index == dict(**pins(), plan=index['plan'], deadline=deadline), 'Changed inventory correction')
    new, _ = read_plan(RUN, index['plan'])

    def unchanged(plan):
        return {k: v for k, v in plan.items() if k not in ('inputs', 'metadata', 'created')} | {
            'inputs': {k: v for k, v in plan['inputs'].items() if k != plan['metadata']}
        }

    need(
        unchanged(old) == unchanged(new) and new['model_manifest_sha256'] == MODELS['qwen4'],
        'Only metadata may change',
    )
    validate_change(read(Path(old['metadata'])), read(Path(new['metadata'])))
    return index['plan'], datetime.fromisoformat(deadline).timestamp()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'start', 'worker'])
    parser.add_argument('--digest')
    parser.add_argument('--budget-seconds', type=int)
    args = parser.parse_args()
    if args.mode == 'prepare':
        return capture()
    plan, deadline = verify_current(args.digest)
    need(
        args.budget_seconds == LIMIT and time.time() + LIMIT + 60 < deadline and not markers(RUN),
        'Outside original window or used',
    )
    if args.mode == 'start':
        from slm_perf import __main__ as perf
        from slm_perf import instrument

        module = 'fastcycle.exam_inventory'
        instrument.MODULES.update([module, 'benchmark_eval.runner'])
        perf.SUPERVISOR_MODULES.add(module)
        need(
            read(ROOT / 'run_defaults.json')['monitoring'] == 'light' and not (RUN / 'performance').exists(),
            'Monitoring required',
        )
        sys.argv = [
            'slm_perf',
            'run',
            '--mode',
            'light',
            '--output',
            str(RUN / 'performance/reference'),
            '--module',
            module,
            '--',
            'worker',
            '--digest',
            args.digest,
            '--budget-seconds',
            str(LIMIT),
        ]
        perf.main()
    else:
        need(globals()['_slm_perf'].mode == 'light', 'Expected monitored worker')
        from benchmark_eval import runner

        old = runner.admission, runner.Ollama
        try:
            runner.admission, runner.Ollama = admission, Reference
            runner.execute(RUN, plan, LIMIT)
        finally:
            runner.admission, runner.Ollama = old
        verify_current(args.digest)


if __name__ == '__main__':
    main()
