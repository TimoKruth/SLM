"""One fixed SLM and two single-use local reference passes on the same sealed requests."""

import argparse
import os
import sys
import time

import psutil

from benchmark_eval.prepare import ROOT, prepare
from benchmark_eval.storage import markers, read_plan, sha, write
from screening.prepare import need
from tools.screen_report import read

from . import exam_reference as reference
from . import gap
from . import study_gap as study
from .admission import admission
from .replication_reference import METADATA
from .run import verify
from .study_gap import PANEL, SLM
from .supervised import inspect_jobs, process_guard

LOCK = PANEL / 'participants.json'
SUITE = SLM / 'requests.json'
MODULE = 'fastcycle.gap_reference'
BUDGETS = {'qwen38': 1800, 'qwen4': 1200}


def check_plan(name, digest, coverage):
    plan, _ = read_plan(PANEL / name, digest)
    need(
        plan['settings'] == reference.profile(name)
        and plan['model_manifest_sha256'] == reference.MODELS[name]
        and plan['suite'] == str(SUITE)
        and plan['inputs'][str(SUITE)] == coverage['requests'] == sha(SUITE)
        and plan['tasks'] == plan['preflight']['supported'] == coverage['draw']['items'],
        'Changed reference or panel',
    )


def freeze(digest):
    plan = verify(study, SLM, digest)
    need(not markers(SLM) and not (SLM / 'authorization.json').exists(), 'Used SLM')
    PANEL.mkdir(mode=0o700)
    references = {}
    for name, seconds in BUDGETS.items():
        config = PANEL / (name + '.json')
        write(config, reference.profile(name))
        result = prepare(config, SUITE, PANEL / name, metadata=METADATA[name])
        check_plan(name, result['plan_sha256'], plan['coverage'])
        references[name] = dict(plan=result['plan_sha256'], seconds=seconds)
    gap.window(study.RECIPE['seconds'] + sum(BUDGETS.values()) + 120)
    write(LOCK, dict(slm=digest, references=references, locked=time.time()))
    return sha(LOCK)


def verify_lock(digest):
    index, actual = read_plan_lock()
    need(
        actual == digest and {k: v['seconds'] for k, v in index['references'].items()} == BUDGETS,
        'Changed participants',
    )
    plan = verify(study, SLM, index['slm'], False)
    for name, item in index['references'].items():
        check_plan(name, item['plan'], plan['coverage'])
    return index


def read_plan_lock():
    digest = sha(LOCK)
    index = read(LOCK)
    need(sha(LOCK) == digest, 'Concurrent participant change')
    return index, digest


def launch(name, digest):
    from slm_perf import __main__ as perf
    from slm_perf import instrument

    verify_lock(digest)
    run = PANEL / name
    gap.window(BUDGETS[name] + 60)
    need(
        not markers(run) and not (run / 'performance').exists() and not (run / 'AUTHORIZATION.json').exists(),
        'Used reference',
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
    gap.window(plan['seconds'] + 5)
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
    parser.add_argument('mode', choices=['freeze', 'start', 'worker'])
    parser.add_argument('name', nargs='?', choices=list(BUDGETS))
    parser.add_argument('--digest', required=True)
    args = parser.parse_args()
    with process_guard():
        if args.mode == 'freeze':
            print(freeze(args.digest))
        elif args.mode == 'start':
            launch(args.name, args.digest)
        else:
            worker(args.name, args.digest)


if __name__ == '__main__':
    main()
