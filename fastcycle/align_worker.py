"""Monitored answer-only fine tuning and isolated greedy evaluation."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import grade, legacy_scorer, load_tasks, prompt_for
from screening.policy import score
from screening.prepare import CHECKPOINT, CHECKPOINT_SHA256, DEV, MODEL, RECIPE, UPDATES, need
from screening.worker import checkpoint, progress, tick
from slm.artifacts import load_tokenizer, resolve_model, validate_weights
from tools.screen_report import read

from .alignment import PILOT


def sparse_loss(model, x, indices, labels, mask):
    import mlx.core as mx
    import mlx.nn as nn

    h = model.embedding(x)
    for block in model.blocks:
        h = block(h)
    h = h.reshape(-1, h.shape[-1])[indices]
    logits = model.embedding.as_linear(model.norm(h))
    loss = nn.losses.cross_entropy(logits, labels, reduction='none')
    return mx.sum(loss * mask) / mx.maximum(mask.sum(), 1)


def pack_targets(ids, mask):
    active = np.flatnonzero(mask[:, 1:])
    n = len(active)
    need(n > 0, 'Missing loss targets')
    width = next(w for w in (128, 512, 1024, 2048) if w >= n)
    positions = np.zeros(width, dtype=np.int32)
    positions[:n] = active
    return (
        positions,
        ids[:, 1:].ravel()[positions].astype(np.int32),
        (np.arange(width) < n).astype(np.float32),
    )


def train(model, files, run, auth, monitor):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    folder = run / 'F'
    folder.mkdir(mode=0o700)
    data = np.load(run / 'F.npy', allow_pickle=False)
    opt = optim.AdamW(learning_rate=3e-5, betas=[0.9, 0.95], weight_decay=0.1, bias_correction=True)
    opt.init(model.trainable_parameters())
    model.train()
    state = [model.state, opt.state]
    grad_fn = nn.value_and_grad(model, sparse_loss)

    def step(x, idx, labels, mask, lr):
        opt.learning_rate = lr
        loss, grads = grad_fn(model, x, idx, labels, mask)
        grads, norm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return loss, norm

    update = mx.compile(step, inputs=state, outputs=state)
    start = time.monotonic()
    tokens = targets = 0
    with (folder / 'steps.jsonl').open('x') as out:
        for i in range(1, UPDATES + 1):
            tick(run, auth)
            ids, weights = data[:, 2 * i - 2 : 2 * i]
            lr = RECIPE['lr'] * min(1.0, i / RECIPE['warmup'])
            with monitor.span('slm.train.main.step'):
                idx, y, m = pack_targets(ids, weights)
                loss, norm = update(
                    mx.array(ids[:, :-1].astype(np.int32)),
                    mx.array(idx),
                    mx.array(y),
                    mx.array(m),
                    mx.array(lr),
                )
                mx.eval(model.parameters(), opt.state, loss, norm)
                loss, norm = loss.item(), norm.item()
            need(math.isfinite(loss) and math.isfinite(norm), 'Nonfinite step')
            tokens += int(np.count_nonzero(ids[:, 1:]))
            targets += int(m.sum())
            row = dict(
                step=i,
                tokens=tokens,
                targets=targets,
                lr=lr,
                loss=loss,
                norm=norm,
                elapsed=time.monotonic() - start,
            )
            out.write(json.dumps(row) + '\n')
            monitor.event(row)
            if i == 1 or i % 25 == 0:
                out.flush()
                os.fsync(out.fileno())
                progress(run, 'F-train', **row)
    tick(run, auth)
    path = checkpoint(folder, model, files.config, files.tokenizer)
    write(folder / 'trained.json', dict(**row, weights=sha(path), steps_sha256=sha(folder / 'steps.jsonl')))


def greedy_generate(model, tok, prompt, maximum, deadline):
    import mlx.core as mx

    from slm.inference import cached_forward

    start = time.monotonic()
    ids = tok.encode('<bos><question>\n' + prompt + '\n<answer>\n').ids
    limit = min(maximum, model.config.context - len(ids))
    need(limit > 0, 'Prompt too long')
    stops = {tok.token_to_id(t) for t in ('<eos>', '<bos>', '<pad>', '<question>')}
    cache = None
    output = []
    reason = 'token_limit'
    for i in range(limit):
        need(time.time() < deadline, 'Deadline')
        logits, cache = cached_forward(model, mx.array([ids], dtype=mx.int32), cache)
        token = int(mx.argmax(logits[:, -1, :], axis=-1).item())
        if not i:
            first = time.monotonic() - start
        if token in stops:
            reason = 'special_token'
            break
        output.append(token)
        ids = [token]
    return dict(
        generated=tok.decode(output),
        generated_tokens=len(output),
        token_budget=limit,
        stop_reason=reason,
        first_token_seconds=first,
    )


def evaluate(model, files, run, auth, phase):
    pilot = phase == 'pilot'
    tasks = load_tasks(PILOT if pilot else DEV)
    tok = load_tokenizer(files)
    scorer = legacy_scorer()
    model.eval()
    folder = run / 'F'
    path = folder / (phase + '.jsonl')
    start = time.monotonic()
    with path.open('x') as out:
        for i, task in enumerate(tasks, 1):
            tick(run, auth)
            text = prompt_for(task) if pilot else task['prompt']
            begin = time.monotonic()
            cap = 240 if pilot else 60
            result = greedy_generate(
                model, tok, text, 1024 if pilot else 256, deadline=min(auth['deadline'], time.time() + cap)
            )
            tick(run, auth)
            need(
                time.monotonic() - begin < cap and result['stop_reason'] in {'special_token', 'token_limit'},
                'Invalid generation',
            )
            row = dict(
                source=task['source'],
                id=task['id'],
                text=result['generated'],
                tokens=result['generated_tokens'],
                stop=result['stop_reason'],
                budget=result['token_budget'],
                first_token_seconds=result['first_token_seconds'],
            )
            row['metrics'] = (
                grade(task, row['text'], scorer) if pilot else score(task, 'original', row, scorer)
            )
            out.write(json.dumps(row) + '\n')
            out.flush()
            os.fsync(out.fileno())
            if i % 10 == 0 or i == len(tasks):
                progress(run, phase, completed=i, total=len(tasks))
    write(
        folder / (phase + '.json'),
        dict(journal=sha(path), seconds=time.monotonic() - start, completed=len(tasks)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', required=True)
    args = parser.parse_args()
    run = args.run
    auth = read(run / 'authorization.json')
    tick(run, auth)
    mon = globals()['_slm_perf']
    need(mon.mode == 'light', 'Monitoring required')
    import mlx.core as mx

    from slm.model import LanguageModel, ModelConfig

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    mx.random.seed(RECIPE['seed'])
    training = args.phase == 'F-train'
    files = (
        resolve_model(MODEL, CHECKPOINT.parent.name)
        if training
        else resolve_model(run / 'F', 'checkpoint-0001000')
    )
    expected = CHECKPOINT_SHA256 if training else read(run / 'F/trained.json')['weights']
    need(
        sha(files.weights) == expected
        and sha(files.tokenizer) == sha(MODEL / 'tokenizer.json')
        and validate_weights(files) == 97536768,
        'Model drift',
    )
    model = LanguageModel(ModelConfig(**files.config))
    model.load_weights(str(files.weights))
    mx.eval(model.parameters())
    if training:
        train(model, files, run, auth, mon)
    else:
        evaluate(model, files, run, auth, args.phase)
    tick(run, auth)


if __name__ == '__main__':
    main()
