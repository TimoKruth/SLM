"""Generate development responses inside a monitored evaluation phase."""

import argparse
import json
import os
import time
from pathlib import Path

from benchmark_eval.runner import admission
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import legacy_scorer, load_tasks
from screening.prepare import DEV, MODEL, need
from screening.worker import progress, tick
from slm.artifacts import load_tokenizer, resolve_model, validate_weights
from tools.screen_report import read

from .design import DESIGN, PHASES, PRIOR, PUBLISHED, grade, render, tasks_for, variants


def evaluate(run, arm, auth, model, tok):
    from slm.inference import greedy_generate

    folder = run / arm
    if arm != 'E':
        folder.mkdir(mode=0o700)
    tasks = load_tasks(DEV)
    scorer = legacy_scorer()
    model.eval()
    for style in variants(arm):
        group = tasks_for(tasks, style)
        path = folder / (style + '.jsonl')
        start = time.monotonic()
        with path.open('x') as out:
            for i, task in enumerate(group, 1):
                tick(run, auth)
                wall, mono = time.time(), time.monotonic()
                limit = DESIGN['task_seconds']
                result = greedy_generate(
                    model,
                    tok,
                    render(task, style),
                    DESIGN['output'],
                    deadline=min(wall + limit, auth['deadline']),
                )
                tick(run, auth)
                need(time.time() - wall < limit and time.monotonic() - mono < limit, 'Task deadline')
                need(
                    result['token_budget'] == DESIGN['output']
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
                row['metrics'] = grade(task, style, row, scorer)
                out.write(json.dumps(row, ensure_ascii=False) + '\n')
                out.flush()
                os.fsync(out.fileno())
                if i % 10 == 0 or i == len(group):
                    progress(run, arm + '-' + style, completed=i, total=len(group))
        write(
            folder / (style + '.json'),
            dict(journal=sha(path), seconds=time.monotonic() - start, completed=len(group)),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=PHASES[1:], required=True)
    args = parser.parse_args()
    run = args.run
    arm = args.phase[0]
    auth = read(run / 'authorization.json')
    tick(run, auth)
    need(
        globals()['_slm_perf'].mode == 'light' and read(run / 'status.json')['phase'] == args.phase,
        'Invalid phase',
    )
    admission()
    import mlx.core as mx

    from slm.model import LanguageModel, ModelConfig

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(12 * 1024**3)
    mx.set_cache_limit(512 * 1024**2)
    mx.random.seed(DESIGN['seed'])
    folder = (run if arm == 'E' else PRIOR) / arm
    files = resolve_model(folder, 'checkpoint-0001000')
    expected = (
        read(folder / 'trained.json')['weights']
        if arm == 'E'
        else read(PUBLISHED)['arms'][arm]['training']['weights_sha256']
    )
    need(
        sha(files.weights) == expected and sha(files.tokenizer) == sha(MODEL / 'tokenizer.json'),
        'Checkpoint drift',
    )
    need(validate_weights(files) == 97536768, 'Unexpected architecture')
    model = LanguageModel(ModelConfig(**files.config))
    model.load_weights(str(files.weights))
    mx.eval(model.parameters())
    evaluate(run, arm, auth, model, load_tokenizer(files))
    tick(run, auth)


if __name__ == '__main__':
    main()
