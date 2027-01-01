"""Continue the exact training stream and publish one chronological endpoint."""

import argparse
import json
import math
import shutil
import time
from collections import Counter
from pathlib import Path

from benchmark_eval.storage import read_plan, write
from screening.prepare import need
from screening.worker import progress, tick
from tools.screen_report import read

from .power_budget import Pacer
from .scratch_data import sampler
from .scratch_worker import Cutoff, development
from .study_hundred import PARENT, PHASE, RECIPE, RUN, START_STEP, START_TOKENS, TARGET, prior


def resume(model, opt, data, folder):
    from slm.optimization import make_training_step
    from slm.train import restore

    state = restore(folder, model, opt, data)
    need(opt.state['step'].item() == state['step'], 'Adam step mismatch')
    update = make_training_step(model, opt, compiled=True)
    state['source_tokens'] = Counter(state['source_tokens'])
    return state, update


def execute(auth, plan, monitor):
    def boundary():
        tick(RUN, auth)
        if min(auth['deadline'] - time.time(), auth['end_monotonic'] - time.monotonic()) <= RECIPE['reserve']:
            raise Cutoff

    guard = Pacer(RUN, boundary, auth['deadline'], require_admission=True)
    guard()
    import mlx.core as mx
    import mlx.optimizers as optim

    from slm.model import LanguageModel, ModelConfig
    from slm.train import checkpoint

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(32 * 2**30)
    mx.set_cache_limit(4 * 2**30)
    data = sampler(prior.RUN, 'train', RECIPE['seed'])
    model = LanguageModel(ModelConfig(**RECIPE['model']))
    opt = optim.AdamW(learning_rate=RECIPE['peak'], betas=[0.9, 0.95], weight_decay=0.1, bias_correction=True)
    state, update = resume(model, opt, data, PARENT)
    need(
        state['step'] == START_STEP
        and state['tokens'] == START_TOKENS
        and state['signature'] == read(prior.RUN / 'authorization.json')['plan_sha256'],
        'Parent mismatch',
    )
    state.update(parent_signature=state['signature'], signature=auth['plan_sha256'], continued_at=time.time())
    folder = RUN / 'model'
    folder.mkdir(mode=0o700)
    write(
        folder / 'config.json',
        dict(
            **RECIPE,
            plan_sha256=auth['plan_sha256'],
            device=mx.device_info(),
            source_weights_by_sequence=data.weights,
        ),
    )
    shutil.copy2(PARENT / 'tokenizer.json', folder / 'tokenizer.json')
    saved = START_STEP
    start = last_save = last_eval = time.monotonic()

    def emit(event, **fields):
        row = dict(
            event=event,
            step=state['step'],
            tokens=state['tokens'],
            elapsed=time.monotonic() - start,
            at=time.time(),
            **fields,
        )
        with (folder / 'metrics.jsonl').open('a') as log:
            log.write(json.dumps(row, allow_nan=False) + '\n')
        progress(RUN, PHASE, **row)

    def save():
        nonlocal saved, last_save
        if state['step'] > saved:
            tick(RUN, auth)
            need(opt.state['step'].item() == state['step'], 'Optimizer drift')
            path = checkpoint(folder, model, opt, data, state)
            saved = state['step']
            last_save = time.monotonic()
            emit('checkpoint', checkpoint=path.name)

    def check():
        boundary()
        if guard.resting:
            save()

    guard.tick = check
    emit('start', resumed=True)
    try:
        while state['tokens'] < TARGET:
            guard()
            x, y, mask, _ = data.batch(RECIPE['batch_size'])
            lr = prior.rate(state['step'], state['tokens'])
            with monitor.span('slm.train.main.step'):
                loss, norm = update(mx.array(x), mx.array(y), mx.array(mask), mx.array(lr))
                mx.eval(model.parameters(), opt.state, loss, norm)
                value, gradient = loss.item(), norm.item()
            need(math.isfinite(value) and math.isfinite(gradient), 'Nonfinite update')
            state['step'] += 1
            state['tokens'] += int(mask.sum())
            state['source_tokens'].update(data.last_batch_source_tokens)
            i = state['step'] - START_STEP
            monitor.event(
                dict(event='train', step=i, tokens=state['tokens'] - START_TOKENS, loss=value, lr=lr)
            )
            if i == 1 or i % 20 == 0 or state['tokens'] >= TARGET:
                emit('train', loss=value, grad_norm=gradient, lr=lr, peak_bytes=mx.get_peak_memory())
            if i == 10 or time.monotonic() - last_save >= RECIPE['checkpoint_seconds']:
                save()
            if state['tokens'] < TARGET and time.monotonic() - last_eval >= RECIPE['eval_seconds']:
                save()
                emit('development', **development(model, prior.RUN, guard))
                last_eval = time.monotonic()
    except Cutoff:
        save()
        raise
    save()
    endpoint = read(folder / read(folder / 'latest.json')['checkpoint'] / 'state.json')
    need(all(endpoint[k] == v for k, v in plan['coverage'].items()), 'Sampler or endpoint mismatch')
    emit('finished', reason='token_target')
    write(
        RUN / 'results.json',
        dict(**state, finished=time.time(), checkpoint=read(folder / 'latest.json')['checkpoint']),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', required=True)
    args = parser.parse_args()
    need(args.run == RUN and args.phase == PHASE, 'Wrong run')
    auth = read(RUN / 'authorization.json')
    plan, _ = read_plan(RUN, auth['plan_sha256'])
    need(plan['recipe'] == RECIPE and auth['budget_seconds'] == RECIPE['seconds'], 'Wrong budget or recipe')
    execute(auth, plan, globals()['_slm_perf'])


if __name__ == '__main__':
    main()
