"""Fair-share training inside one monitored GPU lease, with independent recoverable states."""

import argparse
import json
import math
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import psutil

from benchmark_eval.storage import read_plan, sha, write
from screening.prepare import DATA, need
from screening.worker import progress, tick
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import study_tandem as study
from . import tandem_data as data
from .choice_order import rank
from .joint_worker import make_step
from .power_budget import Pacer
from .scratch_data import sampler
from .scratch_worker import development
from .study_joint import parent


def causal(model, x, y, mask):
    from slm.model import loss_fn

    return loss_fn(model.backbone, x, y, mask)


def consistency(logits, targets):
    import mlx.core as mx
    import mlx.nn as nn

    ce = nn.losses.cross_entropy(logits, targets, reduction='mean')
    logp = nn.log_softmax(logits, axis=-1)
    p = mx.exp(logp)
    mixture = (p[::2] + p[1::2]) * 0.5
    logm = mx.log(mx.maximum(mixture, 1e-30))
    js = mx.mean(mx.sum(p * (logp - mx.repeat(logm, 2, axis=0)), axis=-1))
    return ce + study.RECIPE['consistency'] * js


def choice(model, x, labels):
    return consistency(model.rank(x, labels[:, 1:]), labels[:, 0])


class Stream:
    def __init__(self, run, buckets):
        self.language = sampler(run, 'train', study.RECIPE['seed'])
        self.rng = self.language.rng
        self.order = np.random.default_rng(study.RECIPE['order_seed'])
        self.buckets = buckets

    def batch(self, name, step):
        if (step + 1) % study.TRACKS[name]['period']:
            x, y, mask, answer = self.language.batch(study.RECIPE['batch'])
            return (
                'language',
                (x, y, mask + answer),
                self.language.last_batch_source_tokens,
                int(answer.sum()),
            )
        source, ids, labels = data.choices(self.buckets, self.order)
        return 'choice', (ids, labels), {source: int(np.count_nonzero(ids))}, len(ids) // 2


class Track:
    def __init__(self, run, name, buckets, auth):
        import mlx.core as mx
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten

        from slm.model import ModelConfig

        from .joint_model import JointModel

        self.name = name
        self.folder = run / name
        self.folder.mkdir(mode=0o700)
        spec = study.TRACKS[name]
        cfg = ModelConfig(**{k: spec[k] for k in ('layers', 'dim', 'heads', 'hidden')})
        mx.random.seed(study.RECIPE['seed'])
        self.model = JointModel(cfg, 4)
        self.model.config = cfg
        if spec['initial'] != 'random':
            need(name == '98m' and sha(study.gap.WEIGHTS) == spec['initial'], 'Invalid parent')
            self.model.load_weights(str(study.gap.WEIGHTS), strict=True)
        count = sum(v.size for _, v in tree_flatten(self.model.parameters()))
        need(count == spec['parameters'], 'Unexpected model size')
        self.opt = optim.AdamW(
            learning_rate=spec['peak'], betas=[0.9, 0.95], weight_decay=0.1, bias_correction=True
        )
        self.opt.init(self.model.trainable_parameters())
        self.steps = {
            k: make_step(self.model, self.opt, f) for k, f in [('choice', choice), ('language', causal)]
        }
        mx.eval(self.model.parameters(), self.opt.state)
        self.stream = Stream(run, buckets)
        self.state = dict(
            track=name,
            signature=auth['plan_sha256'],
            step=0,
            seconds=0.0,
            tokens=0,
            source_tokens=Counter(),
            targets=Counter(),
            updates=Counter(),
            by_task=Counter(),
        )
        self.saved = 0
        self.last = 0.0
        write(
            self.folder / 'config.json', dict(spec=spec, recipe=study.RECIPE, plan_sha256=auth['plan_sha256'])
        )
        shutil.copy2(DATA / 'tokenizer.json', self.folder / 'tokenizer.json')

    def save(self):
        from slm.train import checkpoint

        s = self.state
        if self.saved == s['step']:
            return
        need(
            self.opt.state['step'].item() == s['step'] and sum(s['source_tokens'].values()) == s['tokens'],
            'State drift',
        )
        need(shutil.disk_usage(self.folder).free > 16 * 2**30, 'Low disk space')
        s['order_state'] = self.stream.order.bit_generator.state
        checkpoint(self.folder, self.model, self.opt, self.stream, s)
        self.saved = s['step']
        self.last = s['seconds']

    def update(self, monitor):
        import mlx.core as mx

        s = self.state
        task, batch, counts, targets = self.stream.batch(self.name, s['step'])
        lr = study.rate(self.name, s['step'], s['tokens'])
        with monitor.span('slm.train.main.step'):
            start = time.monotonic()
            loss, norm = self.steps[task](mx.array(lr), *map(mx.array, batch))
            mx.eval(self.model.parameters(), self.opt.state, loss, norm)
            elapsed = time.monotonic() - start
        value, gradient = loss.item(), norm.item()
        need(math.isfinite(value) and math.isfinite(gradient) and elapsed > 0, 'Invalid training step')
        s['seconds'] += elapsed
        s['step'] += 1
        s['tokens'] += sum(counts.values())
        s['source_tokens'].update(counts)
        s['targets'][task] += targets
        s['updates'][task] += 1
        s['by_task'][task] += sum(counts.values())
        return dict(
            track=self.name,
            step=s['step'],
            seconds=s['seconds'],
            tokens=s['tokens'],
            task=task,
            loss=value,
            norm=gradient,
            lr=lr,
            elapsed=elapsed,
            targets=targets,
        )


def evaluate(track, when, run, tok, prompts, guard):
    guard()
    name = track.name + '-' + when
    track.model.eval()

    def notify(done, total):
        progress(run, study.PHASE, stage='evaluation', arm=name, completed=done, total=total)

    notify(0, 2 * len(prompts))
    scores = rank(track.model, tok, prompts, 'dual', guard, notify)[:, :2]
    study.predictions(scores, prompts)
    path = run / (name + '.npy')
    with path.open('xb') as f:
        np.save(f, scores, allow_pickle=False)
    diagnostic = development(track.model.backbone, run, guard)
    track.model.train()
    write(run / (name + '-loss.json'), diagnostic)
    return sha(path), diagnostic['macro_answer_loss']


def execute(run, auth, monitor):
    recipe = study.RECIPE

    def boundary():
        tick(run, auth)
        need(
            min(auth['deadline'] - time.time(), auth['end_monotonic'] - time.monotonic())
            > recipe['shutdown_reserve'],
            'Shutdown reserve',
        )

    guard = Pacer(run, boundary, auth['deadline'], require_admission=True)
    guard()
    import mlx.core as mx

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(28 * 2**30)
    mx.set_cache_limit(3 * 2**30)
    tok = load_tokenizer(parent())
    buckets = data.pool(read(run / 'training.json'), tok)
    prompts = read(run / 'requests.json')
    tracks = {}
    journals = {}
    losses = {}
    for name in study.TRACKS:
        guard()
        progress(run, study.PHASE, stage='initializing', arm=name)
        track = Track(run, name, buckets, auth)
        tracks[name] = track
        key = name + '-start'
        journals[key], losses[key] = evaluate(track, 'start', run, tok, prompts, guard)

    def save_all():
        for arm in tracks.values():
            tick(run, auth)
            arm.save()

    def check():
        tick(run, auth)
        if (
            guard.resting
            or min(auth['deadline'] - time.time(), auth['end_monotonic'] - time.monotonic())
            <= recipe['shutdown_reserve']
        ):
            save_all()
        boundary()

    guard.tick = check
    ledger = dict.fromkeys(tracks, 0.0)
    total = 0
    tokens = 0

    def status():
        return {
            k: dict(step=t.state['step'], tokens=t.state['tokens'], seconds=t.state['seconds'], saved=t.saved)
            for k, t in tracks.items()
        }

    with (run / 'steps.jsonl').open('x', buffering=1) as log:
        while (name := study.next_track(ledger, recipe['active_seconds'])) is not None:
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
            if row['step'] == 10 or row['seconds'] - t.last >= recipe['save_seconds']:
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
    save_all()
    for name, t in tracks.items():
        key = name + '-end'
        journals[key], losses[key] = evaluate(t, 'end', run, tok, prompts, guard)
    guard()
    checkpoints = {}
    for name, t in tracks.items():
        need(t.saved == t.state['step'] and t.last >= recipe['active_seconds'], 'Incomplete endpoint')
        folder = t.folder / f'checkpoint-{t.saved:07d}'
        checkpoints[name] = {}
        for file in ('model.safetensors', 'optimizer.npz', 'state.json', 'model_config.json'):
            guard()
            checkpoints[name][file] = sha(folder / file)
    write(
        run / 'locked.json',
        dict(
            at=time.time(),
            journals=journals,
            plan=auth['plan_sha256'],
            losses={key: sha(run / (key + '-loss.json')) for key in losses},
            checkpoints=checkpoints,
            ledger=sha(run / 'steps.jsonl'),
        ),
    )
    plan, _ = read_plan(run, auth['plan_sha256'])
    for p in study.FILES:
        need(sha(run / p) == plan['inputs'][str(run / p)], 'Changed cohort')
    scores = study.score(run, auth['plan_sha256'])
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
