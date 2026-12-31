"""One fixed-window, randomly initialized 26-layer causal decoder."""

import math
from datetime import datetime

from benchmark_eval.prepare import ROOT
from screening.prepare import need

from . import (
    adapter_panel,
    evening_panel,
    gap_panel,
    learning_data,
    replication_panel,
    retired_external,
    retired_panels,
    retired_practice,
)
from .scratch_data import RUN

PHASE = 'scratch'
END = datetime.fromisoformat('2027-01-01T07:00:00+01:00').timestamp()
RESERVE = 120
RECIPE = dict(
    phases=[PHASE],
    deadline=END,
    reserve=RESERVE,
    seed=20260916,
    model=dict(vocab_size=16384, dim=768, layers=26, heads=12, hidden=2048, context=1024),
    parameters=196648704,
    initialization='random',
    dtype='float32',
    batch_size=2,
    peak=3e-4,
    warmup=100,
    schedule_tokens=200000000,
    checkpoint_seconds=300,
    eval_seconds=1800,
    eval_seed=991,
    eval_batches=2,
)
PROTOCOL = ROOT / 'reports/scratch197-2026-12-31/PROTOCOL.md'


def rate(step, tokens):
    progress = min(1.0, tokens / RECIPE['schedule_tokens'])
    return (
        RECIPE['peak']
        * min(1.0, (step + 1) / RECIPE['warmup'])
        * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))
    )


def worker(phase):
    need(phase == PHASE, 'Invalid phase')
    return 'fastcycle.scratch_worker'


def inputs(run):
    need(run == RUN and run.resolve() == RUN, 'Wrong attempt')
    return [
        PROTOCOL,
        run / 'keep.npz',
        run / 'coverage.json',
        adapter_panel.PREVIOUS,
        replication_panel.SUITE,
        gap_panel.BLIND,
        evening_panel.GAP,
        retired_panels.REQUESTS,
        retired_external.REQUESTS,
        learning_data.EXCLUDE,
        *(ROOT / 'runs' / p for p in retired_practice.COHORTS),
        *(
            ROOT / 'fastcycle' / name
            for name in (
                'campaign.py',
                'supervised.py',
                'power_budget.py',
                'scratch_data.py',
                'scratch_launch.py',
                'scratch_worker.py',
                'retired_external.py',
                'retired_panels.py',
                'retired_practice.py',
                'learning_data.py',
                'adapter_panel.py',
                'replication_panel.py',
                'evening_panel.py',
                'gap_panel.py',
                'long_panel.py',
                'options.py',
                'span_data.py',
                'study_memory.py',
            )
        ),
    ]
