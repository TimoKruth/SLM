"""One power-guarded stage with new time counters and cumulative optimizer steps."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import psutil

from benchmark_eval.storage import read_plan, sha, write
from screening.prepare import need
from screening.worker import progress, tick
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import study_rival as study
from . import tandem_worker as base
from .joint_worker import make_step
from .power_budget import Pacer


def pair_mean(values):
    import mlx.core as mx

    # A two-row strided slice can double the second view's derivative in MLX.
    return mx.mean(values.reshape(-1, 2, values.shape[-1]), axis=1)


def consistent_loss(logits, targets):
    import mlx.core as mx
    import mlx.nn as nn

    logp = nn.log_softmax(logits, axis=-1)
    p = mx.exp(logp)
    mixture = pair_mean(p)
    logm = mx.log(mx.maximum(mixture, 1e-30))
    js = mx.mean(mx.sum(p * (logp - mx.repeat(logm, 2, axis=0)), axis=-1))
    return nn.losses.cross_entropy(logits, targets, reduction='mean') + study.RECIPE['consistency'] * js


def consistent(model, x, labels):
    return consistent_loss(model.rank(x, labels[:, 1:]), labels[:, 0])


def pooled_loss(logits, targets):
    import mlx.core as mx
    import mlx.nn as nn

    mean = pair_mean(logits)
    gold = targets[::2]
    true = mx.take_along_axis(mean, gold[:, None], axis=1).squeeze(1)
    wrong = mx.where(mx.arange(mean.shape[1])[None, :] == gold[:, None], -1e9, mean)
    margin = mx.max(wrong, axis=1) - true
    return nn.losses.cross_entropy(mean, gold, reduction='mean') + study.RECIPE['rival_penalty'] * mx.mean(
        mx.logaddexp(margin, 0.0)
    )


def rival(model, x, labels):
    return pooled_loss(model.rank(x, labels[:, 1:]), labels[:, 0])


def restore(track, folder, expected, digest):
    from slm.train import restore as load

    state = load(folder, track.model, track.opt, track.stream)
    need(
        dict(state, sampler_state=track.stream.rng.bit_generator.state) == expected
        and state['track'] == track.name
        and track.opt.state['step'].item() == state['step'],
        'Restored state drift',
    )
    track.stream.order.bit_generator.state = state.pop('order_state')
    for key in ('updates', 'by_task', 'source_tokens', 'targets'):
        state[key] = Counter(state[key])
    state.update(signature=digest, seconds=0.0)
    track.state = state
    track.saved = state['step']
    # Loading replaces the optimizer state object, so capture the restored tensors.
    track.steps = {
        k: make_step(track.model, track.opt, fn)
        for k, fn in [('choice', consistent), ('language', base.causal)]
    }


class Track(base.Track):
    def __init__(self, run, name, buckets, auth):
        super().__init__(run, name, buckets, auth)
        if name == '351m':
            restore(self, study.PARENT, study.validate_parent(), auth['plan_sha256'])
        else:
            need(name == '98m', 'Unexpected track')
            self.steps['choice'] = make_step(self.model, self.opt, rival)
        self.initial_step = self.state['step']
        self.initial_tokens = self.state['tokens']
        write(
            self.folder / 'config.json',
            dict(
                recipe=study.RECIPE,
                track=name,
                plan_sha256=auth['plan_sha256'],
                initial_step=self.initial_step,
                initial_tokens=self.initial_tokens,
                origin=study.RECIPE['restore'] if name == '351m' else study.prior.gap.BASE,
            ),
        )

    def local(self):
        return dict(
            step=self.state['step'] - self.initial_step,
            tokens=self.state['tokens'] - self.initial_tokens,
            seconds=self.state['seconds'],
            saved=max(0, self.saved - self.initial_step),
        )


def execute(run, auth, monitor):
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
    journals, losses = {}, {}

    def evaluate(t, when):
        key = t.name + '-' + when
        journals[key], losses[key] = base.evaluate(t, when, run, tok, prompts, guard)

    for name in study.prior.TRACKS:
        guard()
        progress(run, study.PHASE, stage='initializing', arm=name)
        tracks[name] = Track(run, name, buckets, auth)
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
            plan=digest,
            checkpoints=checkpoints,
            losses={k: sha(run / (k + '-loss.json')) for k in losses},
            ledger=sha(run / 'steps.jsonl'),
        ),
    )
    scores = study.prior.score(run, digest)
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=[study.PHASE], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    monitor = globals()['_slm_perf']
    need(
        run == study.RUN and auth['budget_seconds'] == study.RECIPE['seconds'] and monitor.mode == 'light',
        'Invalid launch',
    )
    execute(run, auth, monitor)


if __name__ == '__main__':
    main()
