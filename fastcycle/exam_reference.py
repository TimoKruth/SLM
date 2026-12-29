"""One private non-thinking reference run, alongside an idle stock loopback server."""

import argparse
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import psutil

from benchmark_eval.backends import Ollama
from benchmark_eval.prepare import ROOT, prepare
from benchmark_eval.settings import Settings
from benchmark_eval.storage import markers, read_plan, sha, write
from screening.prepare import need
from slm_perf.__main__ import active_jobs
from tools.screen_report import read

from .admission import admission, idle_server
from .study_exam import EXAM, RECIPE, SUITE

LIMIT = 3600
MODELS = {
    'qwen38': '22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643',
    'qwen4': '2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd',
}


def runtime_guard(owned):
    need(not active_jobs(), 'Competing GPU job')
    db = Path.home() / 'Library/Application Support/PowerWatch/data/powerwatch.sqlite3'
    with sqlite3.connect(db.as_uri() + '?mode=ro', uri=True, timeout=1) as conn:
        row = conn.execute(
            'SELECT ts,power_source,thermal_state FROM samples ORDER BY ts DESC LIMIT 1'
        ).fetchone()
    need(
        row
        and -5 <= time.time() - row[0] <= 90
        and row[1] == 'AC Power'
        and row[2] not in ('serious', 'critical'),
        'Power or thermal pressure',
    )
    pressure = int(
        subprocess.check_output(['sysctl', '-n', 'kern.memorystatus_vm_pressure_level'], timeout=3)
    )
    need(pressure in (1, 2), 'Critical memory pressure')
    for p in psutil.process_iter(['name']):
        if 'ollama' not in (p.info['name'] or '').lower():
            continue
        try:
            if p == owned or owned in p.parents():
                continue
            args = p.cmdline()
            need('runner' not in args, 'Competing Ollama runner')
            if 'serve' in args:
                idle_server(p)
        except psutil.NoSuchProcess:
            continue


class Reference(Ollama):
    next_check = 0

    def observe(self):
        super().observe()
        # The frozen watchdog calls observe even during startup. The close path
        # must always be able to terminate owned processes after a guard failure.
        if self._closed or self.process is None or self.process.poll() is not None:
            return
        if time.monotonic() >= self.next_check:
            runtime_guard(psutil.Process(self.process.pid))
            self.next_check = time.monotonic() + 5


def profile(name):
    config = Settings.load(ROOT / 'benchmark_eval/profiles' / (name + '.json')).to_dict()
    config.update(
        context_tokens=16384, max_output_tokens=RECIPE['output'], task_seconds=RECIPE['task_seconds']
    )
    return config


def pins():
    paths = [
        ROOT / 'fastcycle' / name
        for name in (
            'exam_reference.py',
            'admission.py',
            'study_exam.py',
            'study_transfer.py',
            'adapter.py',
            'evidence.py',
            'calculation.py',
            'decoding.py',
            'select_worker.py',
            'selection.py',
            'alignment.py',
            'align_data.py',
            '__init__.py',
        )
    ]
    paths.extend(
        [
            ROOT / 'tools/screen_report.py',
            ROOT / 'tools/diagnose_reference_pilot.py',
            ROOT / 'wording/design.py',
            EXAM / 'seal.json',
            ROOT / 'reports/transfer-2026-12-29/PROTOCOL.md',
        ]
    )
    for directory in ('screening', 'prompt_study'):
        paths.extend((ROOT / directory).glob('*.py'))
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def arm(name, digest):
    run = EXAM / name
    plan, _ = read_plan(run, digest)
    need(
        plan['settings'] == profile(name) and plan['model_manifest_sha256'] == MODELS[name], 'Reference drift'
    )
    need(
        plan['suite'] == str(SUITE)
        and sha(SUITE) == RECIPE['requests']
        and plan['tasks'] == plan['preflight']['supported'] == 520,
        'Wrong suite or context',
    )
    return run


def prepare_all():
    metadata = ROOT / 'runs/dev-pilot-2026-12-28'
    plans = {}
    for name in MODELS:
        config = EXAM / (name + '.json')
        write(config, profile(name))
        info = prepare(config, SUITE, EXAM / name, metadata=metadata / (name + '-metadata.json'))
        plans[name] = info['plan_sha256']
        arm(name, plans[name])
    write(EXAM / 'references.json', dict(plans=plans, inputs=pins(), budget_seconds=LIMIT))
    return sha(EXAM / 'references.json')


def verify(name, digest):
    path = EXAM / 'references.json'
    need(sha(path) == digest, 'Wrong reference plan')
    index = read(path)
    need(index['inputs'] == pins() and index['budget_seconds'] == LIMIT, 'Reference launcher changed')
    plan_hash = index['plans'][name]
    return arm(name, plan_hash), plan_hash


def launch(name, digest, seconds):
    from slm_perf import __main__ as perf
    from slm_perf import instrument

    run, _ = verify(name, digest)
    defaults = read(ROOT / 'run_defaults.json')
    need(
        defaults['monitoring'] == 'light'
        and seconds == LIMIT
        and not markers(run)
        and not (run / 'performance').exists(),
        'Budget or state conflict',
    )
    admission()
    need(psutil.virtual_memory().available >= 24 * 2**30, 'Insufficient available memory')
    module = 'fastcycle.exam_reference'
    instrument.MODULES.update([module, 'benchmark_eval.runner'])
    perf.SUPERVISOR_MODULES.add(module)
    sys.argv = [
        'slm_perf',
        'run',
        '--mode',
        'light',
        '--output',
        str(run / 'performance' / 'reference'),
        '--warmup-steps',
        str(defaults['warmup_steps']),
        '--flush-seconds',
        str(defaults['flush_seconds']),
        '--module',
        module,
        '--',
        'worker',
        name,
        '--digest',
        digest,
        '--budget-seconds',
        str(seconds),
    ]
    perf.main()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'start', 'worker'])
    parser.add_argument('name', choices=list(MODELS), nargs='?')
    parser.add_argument('--digest')
    parser.add_argument('--budget-seconds', type=int)
    args = parser.parse_args()
    if args.mode == 'prepare':
        print(prepare_all())
    elif args.mode == 'start':
        launch(args.name, args.digest, args.budget_seconds)
    else:
        need(
            globals()['_slm_perf'].mode == 'light' and args.budget_seconds == LIMIT,
            'Expected monitored launcher',
        )
        from benchmark_eval import runner

        run, digest = verify(args.name, args.digest)
        # Bind only in this isolated monitored process. All ownership, blob
        # verification, absolute deadlines, cancellation and reporting stay
        # with the version-2 runner. Revert the bindings even on failure.
        old = runner.admission, runner.Ollama
        try:
            runner.admission, runner.Ollama = admission, Reference
            runner.execute(run, digest, LIMIT)
        finally:
            runner.admission, runner.Ollama = old
        verify(args.name, args.digest)


if __name__ == '__main__':
    main()
