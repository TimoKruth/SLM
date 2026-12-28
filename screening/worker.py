"""One monitored training or development phase, admitted by the screening supervisor."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from benchmark_eval.runner import admission
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import legacy_scorer, load_tasks
from slm.artifacts import load_tokenizer, resolve_model, validate_weights

from .policy import question, score
from .prepare import CHECKPOINT, CHECKPOINT_SHA256, DEV, MODEL, PROMPTS, RECIPE, UPDATES, need


def tick(run, auth):
    need(os.getppid() == auth['parent'] and not (run / 'STOP').exists(), 'Parent exited or STOP requested')
    need(time.time() < auth['deadline'] and time.monotonic() < auth['end_monotonic'], 'Budget expired')


def progress(run, phase, **metrics):
    write(run / 'progress.json', dict(phase=phase, heartbeat=time.time(), **metrics))


def checkpoint(folder, model, config, tok_path):
    tmp = folder / 'pending'
    tmp.mkdir()
    model.save_weights(str(tmp / 'model.safetensors'))
    write(tmp / 'model_config.json', config)
    write(folder / 'config.json', dict(model=config, updates=UPDATES, parameters=97536768))
    (folder / 'tokenizer.json').write_bytes(tok_path.read_bytes())
    tmp.rename(folder / 'checkpoint-0001000')
    files = resolve_model(folder, 'checkpoint-0001000')
    need(validate_weights(files) == 97536768, 'Incomplete checkpoint')
    write(folder / 'latest.json', dict(checkpoint='checkpoint-0001000'))
    return files.weights


def train(run, arm, auth, model, config, tok_path):
    import mlx.core as mx
    import mlx.optimizers as optim

    from slm.optimization import make_training_step

    folder = run / arm
    folder.mkdir(mode=0o700)
    data = np.load(run / f'{arm}.npy', allow_pickle=False)
    optimizer = optim.AdamW(learning_rate=3e-5, betas=[0.9, 0.95], weight_decay=0.1, bias_correction=True)
    model.train()
    update = make_training_step(model, optimizer, compiled=True)
    tokens = 0
    start = time.monotonic()
    with (folder / 'steps.jsonl').open('x') as history:
        for i in range(1, UPDATES + 1):
            tick(run, auth)
            ids, weights = data[:, 2 * i - 2 : 2 * i]
            lr = RECIPE['lr'] * min(1.0, i / RECIPE['warmup'])
            with globals()['_slm_perf'].span('slm.train.main.step'):
                x = mx.array(ids[:, :-1].astype(np.int32))
                y = mx.array(ids[:, 1:].astype(np.int32))
                mask = mx.array(weights[:, 1:].astype(np.float32))
                loss, norm = update(x, y, mask, mx.array(lr))
                mx.eval(model.parameters(), optimizer.state, loss, norm)
                loss, norm = loss.item(), norm.item()
            need(math.isfinite(loss) and math.isfinite(norm), 'Nonfinite update')
            tokens += int(np.count_nonzero(weights[:, 1:]))
            record = dict(step=i, tokens=tokens, loss=loss, norm=norm, lr=lr)
            history.write(json.dumps(record) + '\n')
            globals()['_slm_perf'].event(record)
            if i == 1 or i % 25 == 0:
                history.flush()
                os.fsync(history.fileno())
                progress(run, arm, **record)
    tick(run, auth)
    path = checkpoint(folder, model, config, tok_path)
    write(folder / 'trained.json', dict(**record, weights=sha(path), seconds=time.monotonic() - start))


def evaluate(run, arm, auth, model, tok):
    from slm.inference import greedy_generate

    tasks = load_tasks(DEV)
    model.eval()
    scorer = legacy_scorer()
    for style in PROMPTS:
        phase = arm + '-' + style
        start = time.monotonic()
        path = run / arm / (style + '.jsonl')
        with path.open('x') as journal:
            for i, task in enumerate(tasks):
                tick(run, auth)
                wall = time.time()
                monotonic = time.monotonic()
                result = greedy_generate(
                    model, tok, question(task, style), 256, deadline=min(auth['deadline'], wall + 60)
                )
                tick(run, auth)
                need(time.monotonic() - monotonic < 60 and time.time() - wall < 60, 'Task deadline')
                need(
                    result['token_budget'] == 256
                    and result['stop_reason'] in {'special_token', 'token_limit'},
                    'Invalid generation',
                )
                row = dict(
                    source=task['source'],
                    id=task['id'],
                    text=result['generated'],
                    tokens=result['generated_tokens'],
                    stop=result['stop_reason'],
                )
                row['metrics'] = score(task, style, row, scorer)
                journal.write(json.dumps(row, ensure_ascii=False) + '\n')
                journal.flush()
                os.fsync(journal.fileno())
                if i % 10 == 0 or i + 1 == len(tasks):
                    progress(run, phase, completed=i + 1, total=len(tasks))
        write(
            run / arm / (style + '.json'),
            dict(journal=sha(path), seconds=time.monotonic() - start, completed=len(tasks)),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', required=True)
    args = parser.parse_args()
    run = args.run
    phase = args.phase
    arm = phase[0]
    auth = json.loads((run / 'authorization.json').read_bytes())
    tick(run, auth)
    need(
        globals()['_slm_perf'].mode == 'light'
        and json.loads((run / 'status.json').read_bytes())['phase'] == phase,
        'Wrong phase',
    )
    admission()
    import mlx.core as mx

    from slm.model import LanguageModel, ModelConfig

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 1024**3)
    mx.set_cache_limit(512 * 1024**2)
    mx.random.seed(RECIPE['seed'])
    training = phase.endswith('-train')
    if training:
        files = resolve_model(MODEL, CHECKPOINT.parent.name)
        digest = CHECKPOINT_SHA256
    else:
        files = resolve_model(run / arm)
        digest = json.loads((run / arm / 'trained.json').read_bytes())['weights']
    need(
        sha(files.weights) == digest and sha(files.tokenizer) == sha(MODEL / 'tokenizer.json'), 'Model drift'
    )
    need(validate_weights(files) == 97536768, 'Invalid model')
    model = LanguageModel(ModelConfig(**files.config))
    model.load_weights(str(files.weights))
    mx.eval(model.parameters())
    if training:
        train(run, arm, auth, model, files.config, files.tokenizer)
    else:
        evaluate(run, arm, auth, model, load_tokenizer(files))
    tick(run, auth)


if __name__ == '__main__':
    main()
