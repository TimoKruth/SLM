"""Reusable, independently budgeted two-track stage with sealed control journals."""

import argparse
import json
import shutil
import time
from pathlib import Path

import psutil

from benchmark_eval.storage import read_plan, sha, write
from screening.prepare import need
from screening.worker import progress, tick
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import tandem_worker as base
from .power_budget import Pacer


def execute(study, track_factory, control, run, auth, monitor):
    recipe = study.RECIPE
    tracks = {}

    def guard_clock():
        tick(run, auth)
        reserve = (
            min(auth['deadline'] - time.time(), auth['end_monotonic'] - time.monotonic())
            <= recipe['shutdown_reserve']
        )
        if reserve or guard.resting:
            for t in tracks.values():
                tick(run, auth)
                t.save()
        need(not reserve, 'Shutdown reserve')

    guard = Pacer(run, guard_clock, auth['deadline'], require_admission=True)
    guard()
    import mlx.core as mx

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(28 * 2**30)
    mx.set_cache_limit(3 * 2**30)
    tok = load_tokenizer(base.parent())
    buckets = study.data.pool(read(run / 'training.json'), tok)
    prompts = read(run / 'requests.json')
    journals, losses, controls = {}, {}, {}

    def evaluate(t, when):
        key = t.name + '-' + when
        journals[key], losses[key] = base.evaluate(t, when, run, tok, prompts, guard)
        controls[key] = control(t, key, run, tok, prompts, guard)

    for name in study.prior.TRACKS:
        guard()
        progress(run, study.PHASE, stage='initializing', arm=name)
        tracks[name] = track_factory(run, name, buckets, auth, tok)
        evaluate(tracks[name], 'start')
    for name, phase in [('351m', 'end'), ('98m', 'start')]:
        need(
            abs(losses[name + '-start'] - read(study.RECEIPT)['losses'][name + '-' + phase]) <= 1e-5,
            'Parent loss drift',
        )
    ledger = dict.fromkeys(tracks, 0.0)
    total = tokens = 0

    def status():
        return {k: t.local() for k, t in tracks.items()}

    with (run / 'steps.jsonl').open('x', buffering=1) as log:
        while (name := study.prior.next_track(ledger, recipe['active_seconds'])) is not None:
            guard()
            if total % 20 == 0:
                need(psutil.virtual_memory().available >= 6 * 2**30, 'Low memory')
            t = tracks[name]
            previous = t.state['tokens']
            row = t.update(monitor)
            ledger[name] = row['seconds']
            tokens += row['tokens'] - previous
            total += 1
            log.write(json.dumps(row, allow_nan=False) + '\n')
            monitor.event(dict(event='train', step=total, tokens=tokens, loss=row['loss'], lr=row['lr']))
            if row['step'] == t.initial_step + 10 or row['seconds'] - t.last >= recipe['save_seconds']:
                guard()
                t.save()
            if total <= 10 or total % 10 == 0:
                progress(
                    run,
                    study.PHASE,
                    stage='training',
                    step=total,
                    tokens=tokens,
                    tracks=status(),
                    peak_mib=round(mx.get_peak_memory() / 2**20, 2),
                )
    checkpoints = {}
    for name, t in tracks.items():
        guard()
        t.save()
        need(t.saved == t.state['step'] and t.last >= recipe['active_seconds'], 'Incomplete endpoint')
        folder = t.folder / f'checkpoint-{t.saved:07d}'
        checkpoints[name] = {}
        for p in ('model.safetensors', 'optimizer.npz', 'state.json', 'model_config.json'):
            guard()
            checkpoints[name][p] = sha(folder / p)
    for t in tracks.values():
        evaluate(t, 'end')
    guard()
    digest = auth['plan_sha256']
    plan, _ = read_plan(run, digest)
    for p in study.FILES:
        need(sha(run / p) == plan['inputs'][str(run / p)], 'Changed cohort')
    write(
        run / 'locked.json',
        dict(
            at=time.time(),
            journals=journals,
            controls=controls,
            plan=digest,
            checkpoints=checkpoints,
            losses={k: sha(run / (k + '-loss.json')) for k in losses},
            ledger=sha(run / 'steps.jsonl'),
        ),
    )
    scores = study.score(run, digest)
    guard()
    write(
        run / 'results.json',
        dict(
            tracks=status(),
            scores=scores,
            losses=losses,
            steps=total,
            tokens=tokens,
            peak_mib=round(mx.get_peak_memory() / 2**20, 2),
        ),
    )


def launch(study, track_factory, control, monitor):
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=[study.PHASE], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    need(shutil.disk_usage(run).free > 24 * 2**30, 'Low disk')
    need(
        run == study.RUN and auth['budget_seconds'] == study.RECIPE['seconds'] and monitor.mode == 'light',
        'Invalid launch',
    )
    execute(study, track_factory, control, run, auth, monitor)
