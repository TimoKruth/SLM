"""Freeze participating local references before any replication answer is generated."""

import argparse
import os
import sys
import time
from datetime import datetime

import psutil

from benchmark_eval.prepare import ROOT, prepare
from benchmark_eval.storage import markers, read_plan, sha, write
from screening.prepare import need
from tools.screen_report import read

from . import exam_reference as reference
from . import study_replication as study
from .admission import admission
from .replication_panel import PANEL, SUITE, verify_seal
from .run import verify
from .supervised import inspect_jobs, process_guard

SLM = ROOT / 'runs/replication-slm-2026-12-30'
LOCK = PANEL / 'participants.json'
CUTOFF = datetime.fromisoformat('2026-12-30T06:00:00+01:00').timestamp()
MODULE = 'fastcycle.replication_reference'
METADATA = {
    'qwen38': ROOT / 'runs/dev-pilot-2026-12-28/qwen38-metadata.json',
    'qwen4': ROOT / 'runs/challenge-2026-12-29/qwen4-current-metadata.json',
}


def check_plan(name, digest):
    seal = verify_seal(study.RECIPE['seal'])
    plan, _ = read_plan(PANEL / name, digest)
    need(
        plan['settings'] == reference.profile(name)
        and plan['model_manifest_sha256'] == reference.MODELS[name]
        and plan['suite'] == str(SUITE)
        and plan['inputs'][str(SUITE)] == seal['requests']
        and plan['tasks'] == plan['preflight']['supported'] == seal['coverage']['items'],
        'Reference drift',
    )


def prepare_all():
    verify_seal(study.RECIPE['seal'])
    plans = {}
    for name in METADATA:
        config = PANEL / (name + '.json')
        need(not config.exists(), 'Used reference preparation')
        write(config, reference.profile(name))
        result = prepare(config, SUITE, PANEL / name, metadata=METADATA[name])
        plans[name] = result['plan_sha256']
        check_plan(name, plans[name])
    write(PANEL / 'reference-plans.json', plans)
    return plans


def freeze(digest, budgets):
    need(
        not LOCK.exists() and not markers(SLM) and not (SLM / 'authorization.json').exists(),
        'Already locked or used SLM',
    )
    verify(study, SLM, digest)
    plans = read(PANEL / 'reference-plans.json')
    selected = {}
    for name, seconds in budgets.items():
        check_plan(name, plans[name])
        need(
            not markers(PANEL / name) and not (PANEL / name / 'AUTHORIZATION.json').exists(), 'Used reference'
        )
        need(0 <= seconds <= 3600, 'Invalid reference cap')
        if seconds:
            selected[name] = dict(plan=plans[name], seconds=seconds)
    need(time.time() + study.RECIPE['seconds'] + sum(budgets.values()) + 120 < CUTOFF, 'Insufficient window')
    write(LOCK, dict(slm=digest, references=selected, locked=time.time(), seal=study.RECIPE['seal']))
    return sha(LOCK)


def verify_lock(digest):
    need(sha(LOCK) == digest, 'Participation changed')
    index = read(LOCK)
    need(index['seal'] == study.RECIPE['seal'], 'Panel changed')
    verify_seal(index['seal'])
    verify(study, SLM, index['slm'], False)
    for name, item in index['references'].items():
        check_plan(name, item['plan'])
    return index


def launch(name, digest):
    from slm_perf import __main__ as perf
    from slm_perf import instrument

    index = verify_lock(digest)
    run = PANEL / name
    seconds = index['references'][name]['seconds']
    need(
        time.time() + seconds + 60 < CUTOFF and not markers(run) and not (run / 'performance').exists(),
        'Used reference or insufficient time',
    )
    defaults = read(ROOT / 'run_defaults.json')
    need(defaults['monitoring'] == 'light', 'Monitoring required')
    admission()
    need(psutil.virtual_memory().available >= 24 * 2**30, 'Insufficient available memory')
    instrument.MODULES.update([MODULE, 'benchmark_eval.runner'])
    perf.SUPERVISOR_MODULES.add(MODULE)
    sys.argv = [
        'slm_perf',
        'run',
        '--mode',
        'light',
        '--output',
        str(run / 'performance/reference'),
        '--warmup-steps',
        str(defaults['warmup_steps']),
        '--flush-seconds',
        str(defaults['flush_seconds']),
        '--module',
        MODULE,
        '--',
        'worker',
        name,
        '--digest',
        digest,
    ]
    perf.main()


def worker(name, digest):
    from benchmark_eval import runner

    need(globals()['_slm_perf'].mode == 'light', 'Monitoring required')
    plan = verify_lock(digest)['references'][name]
    need(time.time() + plan['seconds'] < CUTOFF, 'Insufficient time')
    old = runner.admission, runner.Ollama, reference.active_jobs
    try:
        runner.admission, runner.Ollama = admission, reference.Reference
        reference.active_jobs = lambda: inspect_jobs(old[2])
        runner.execute(PANEL / name, plan['plan'], plan['seconds'])
    finally:
        runner.admission, runner.Ollama, reference.active_jobs = old
    verify_lock(digest)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'freeze', 'start', 'worker'])
    parser.add_argument('name', nargs='?', choices=list(METADATA))
    parser.add_argument('--digest')
    for name in METADATA:
        parser.add_argument('--' + name + '-seconds', type=int, default=0)
    args = parser.parse_args()
    with process_guard():
        if args.mode == 'prepare':
            print(prepare_all())
        elif args.mode == 'freeze':
            print(freeze(args.digest, {k: getattr(args, k + '_seconds') for k in METADATA}))
        elif args.mode == 'start':
            launch(args.name, args.digest)
        else:
            worker(args.name, args.digest)


if __name__ == '__main__':
    main()
