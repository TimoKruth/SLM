"""CPU-only MLX adapter training with a new one-shot authorization."""

import argparse
import gc
import os
from pathlib import Path

from benchmark_eval.storage import sha, write
from screening.prepare import need
from screening.worker import progress, tick
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import study_binding as original
from . import study_day as study
from .binding_worker import train
from .cpu_reserve import Guard
from .learning_worker import assess, train_events
from .long_worker import model_for
from .recall_worker import adapter
from .study_day import batches, data, parent
from .study_recall import fact_dev


def main():
    monitor = globals()['_slm_perf']
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['binding'], required=True)
    run = parser.parse_args().run
    auth = read(run / 'authorization.json')
    need(
        run == study.RUN
        and monitor.mode == 'light'
        and auth['budget_seconds'] == study.RECIPE['seconds']
        and auth['deadline'] <= study.END,
        'Invalid CPU plan or budget',
    )
    need(
        all(
            os.environ.get(k) == '1'
            for k in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS')
        ),
        'Single-thread math required',
    )
    guard = Guard(run, lambda: tick(run, auth), study.END)
    guard()
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    from .low_rank import load

    need(mx.default_device() == mx.cpu, 'CPU device required')
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    tok = load_tokenizer(parent())
    rows = read(study.FACTS)
    questions = original.questions(rows)
    dev = [t['prompt'] for t, _ in fact_dev()[1]]
    results = {}
    elapsed = 0.0

    def notice(name, stage):
        return lambda done, total: progress(
            run, 'binding', arm=name, stage=stage, completed=done, total=total
        )

    for index, name in enumerate(['start', *study.ARMS]):
        guard()
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        folder = run / name
        folder.mkdir(mode=0o700)
        if name == 'start':
            model = model_for(12)
            result = {}
        else:
            seed, fold, _, _ = study.spec(name)
            subset = study.half(rows, fold)
            packed = batches.training_frames(data.pack(tok, subset, False))
            events = train_events(
                run, 'binding', name, monitor, study.TOTAL, (index - 1) * data.STEPS, elapsed
            )
            result = train(folder, subset, packed, guard, monitor, events)
            elapsed += result['train_seconds']
            guard()
            model = adapter(seed)
            load(model.backbone, folder / 'adapter.safetensors')
        result['probe'] = assess(
            model, tok, questions, folder / 'probe.jsonl', guard, notice(name, 'probe'), 16
        )
        result['dev'] = assess(
            model, tok, dev, folder / 'development.jsonl', guard, notice(name, 'development')
        )
        results[name] = result
        write(run / 'results.json', dict(fits=results))
        del model
    guard()
    write(run / 'results.json', dict(fits=results, device='cpu', power_digest=sha(run / 'battery.jsonl')))


if __name__ == '__main__':
    main()
