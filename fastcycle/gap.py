"""Common inputs and admission window for the six-phase comparison."""

import time
from datetime import datetime

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from screening.prepare import need
from tools.screen_report import read

from .study_joint_eval import WEIGHTS
from .study_joint_speed import EVAL, EVIDENCE

REPORTS = ROOT / 'reports/gap-2026-12-30'
END = datetime.fromisoformat('2026-12-30T15:45:00+01:00').timestamp()
START = END - 10800
BASE = '3235473b59b23bb14e010455798c2ef6dfc55aef780cff679169a30bac61cfe1'
SEEDS = [30123101, 30123102]


def window(seconds):
    need(START <= time.time() <= END - seconds and seconds > 0, 'Outside fixed campaign window')


def common(files):
    from . import study_joint_speed as speed

    return (
        speed.inputs(EVAL)
        + [REPORTS / 'PROTOCOL.md']
        + [
            ROOT / 'fastcycle' / (name + '.py')
            for name in ('gap', 'study_joint_speed', 'supervised', 'campaign', *files)
        ]
    )


def baseline():
    meta = read(EVIDENCE)
    need(
        sha(WEIGHTS) == BASE == meta['training']['training']['weights']
        and sha(EVAL / 'breadth.jsonl') == meta['journals']['breadth']['sha256']
        and read(EVAL / 'status.json')['status'] == 'completed',
        'Base drift',
    )


def init(run, phase, seconds, monitor):
    from screening.worker import tick

    auth = read(run / 'authorization.json')
    need(
        monitor.mode == 'light'
        and START <= auth['start'] < auth['deadline'] <= END
        and auth['budget_seconds'] == seconds,
        'Wrong budget or monitoring',
    )

    def guard():
        tick(run, auth)

    guard()
    import mlx.core as mx

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    return guard


def validate_run(run, plan):
    auth = read(run / 'authorization.json')
    need(
        START <= auth['start'] < auth['deadline'] <= END
        and auth['budget_seconds'] == plan['recipe']['seconds'],
        'Run outside budget',
    )
