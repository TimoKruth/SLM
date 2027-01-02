"""Interleave four disposable precision replicas in one guarded lease."""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import psutil

from benchmark_eval.storage import read_plan, sha, write
from screening.prepare import need
from screening.worker import progress, tick
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import study_precision as study
from . import tandem_worker as base
from .choice_order import rank
from .joint_worker import make_step
from .power_budget import Pacer
from .rival_worker import consistent, restore


class Trace(base.Stream):
    def batch(self, name, step):
        batch = super().batch(name, step)
        self.digest = study.fingerprint(batch[1])
        return batch


def replica(run, auth, buckets, name, mode):
    from .mixed_step import make_mixed_step

    folder = run / mode
    if not folder.exists():
        folder.mkdir(mode=0o700)
        for f in ('coverage.json', 'keep.npz'):
            shutil.copyfile(run / f, folder / f)
            need(sha(run / f) == sha(folder / f), 'Data copy changed')
    track = base.Track(folder, name, buckets, auth)
    track.stream = Trace(run, buckets)
    if name == '351m':
        restore(track, study.PARENT, study.validate_parent(), auth['plan_sha256'])
    build = make_mixed_step if mode == 'bf16' else make_step
    track.steps = {
        'language': build(track.model, track.opt, base.causal),
        'choice': build(track.model, track.opt, consistent),
    }
    track.initial = track.state['step']
    return track


def validate(track):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    need(track.opt.state['step'].item() == track.state['step'], 'Optimizer counter drift')
    for tree in (track.model.parameters(), track.opt.state):
        arrays = [
            a
            for _, a in tree_flatten(tree)
            if isinstance(a, mx.array) and mx.issubdtype(a.dtype, mx.floating)
        ]
        need(arrays and all(a.dtype == mx.float32 for a in arrays), 'Changed precision')
        for i in range(0, len(arrays), 24):
            need(
                mx.all(mx.stack([mx.all(mx.isfinite(a)) for a in arrays[i : i + 24]])).item(),
                'Nonfinite state',
            )


def execute(run, auth, monitor):
    import mlx.core as mx

    def clock():
        tick(run, auth)
        need(
            min(auth['deadline'] - time.time(), auth['end_monotonic'] - time.monotonic())
            > study.RECIPE['shutdown_reserve'],
            'Shutdown reserve',
        )
        need(psutil.virtual_memory().available >= 6 * 2**30, 'Low memory')

    guard = Pacer(run, clock, auth['deadline'], require_admission=True)
    guard()
    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(28 * 2**30)
    mx.set_cache_limit(2 * 2**30)
    tok = load_tokenizer(study.parent())
    buckets = study.data.pool(read(run / 'training.json'), tok)
    prompts = read(run / 'requests.json')
    tracks = {}
    for n, m in study.ARMS:
        guard()
        progress(run, study.PHASE, stage='initializing', arm=n + '-' + m)
        tracks[n, m] = replica(run, auth, buckets, n, m)
    times = dict.fromkeys(study.ARMS, 0.0)
    journals = {}
    total = tokens = 0
    with (run / 'steps.jsonl').open('x', buffering=1) as log:
        while (key := study.pick(times, study.RECIPE['active_seconds'])) is not None:
            guard()
            track = tracks[key]
            before = track.state['tokens']
            row = track.update(monitor)
            row.update(mode=key[1], new_tokens=row['tokens'] - before, batch_hash=track.stream.digest)
            log.write(json.dumps(row, allow_nan=False) + '\n')
            times[key] = row['seconds']
            total += 1
            tokens += row['new_tokens']
            monitor.event(dict(event='train', step=total, tokens=tokens, loss=row['loss'], lr=row['lr']))
            if total % 5 == 0 or total == 1:
                progress(
                    run,
                    study.PHASE,
                    stage='training',
                    step=total,
                    tokens=tokens,
                    active={n + '-' + m: t for (n, m), t in times.items()},
                )
            if row['step'] - track.initial == study.RECIPE['snapshot']:
                guard()
                label = '-'.join(key)
                track.model.eval()
                scores = rank(track.model, tok, prompts, 'dual', guard, lambda *_: None)[:, :2]
                track.model.train()
                study.prior.predictions(scores, prompts)
                p = run / (label + '.npy')
                with p.open('xb') as f:
                    np.save(f, scores, allow_pickle=False)
                journals[label] = sha(p)
    states = {}
    for key, track in tracks.items():
        guard()
        validate(track)
        states['-'.join(key)] = dict(
            step=track.state['step'],
            tokens=track.state['tokens'],
            sampler=track.stream.rng.bit_generator.state,
            order=track.stream.order.bit_generator.state,
        )
    guard()
    digest = auth['plan_sha256']
    plan, _ = read_plan(run, digest)
    need(
        len(journals) == 4 and all(sha(run / p) == plan['inputs'][str(run / p)] for p in study.FILES),
        'Cohort drift or short run',
    )
    lock = dict(
        plan=digest, at=time.time(), journals=journals, ledger=sha(run / 'steps.jsonl'), states=states
    )
    write(run / 'locked.json', lock)
    scores = study.grade(run, lock)
    guard()
    write(
        run / 'results.json',
        dict(steps=total, tokens=tokens, scores=scores, peak_mib=round(mx.get_peak_memory() / 2**20, 2)),
    )


def main(monitor):
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=[study.PHASE], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    need(
        run == study.RUN and auth['budget_seconds'] == study.RECIPE['seconds'] and monitor.mode == 'light',
        'Invalid launch',
    )
    need(
        shutil.disk_usage(run).free > 24 * 2**30 and psutil.virtual_memory().available > 24 * 2**30,
        'Insufficient headroom',
    )
    execute(run, auth, monitor)


if __name__ == '__main__':
    main(globals()['_slm_perf'])
