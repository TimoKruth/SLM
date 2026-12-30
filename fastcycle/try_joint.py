"""Explicit, read-only local inference with the audited experimental joint endpoint."""

import argparse
import json
import sys
import time
from contextlib import nullcontext

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from screening.prepare import need
from slm.artifacts import load_tokenizer
from slm.chat import validate_text
from slm_perf.gpu_lease import GPULease
from tools.screen_report import read

from .admission import admission
from .answer import parse
from .joint_batch import batch
from .study_joint import parent
from .study_joint_eval import RECIPE, TRAIN, WEIGHTS
from .supervised import process_guard

REPORT = ROOT / 'reports/overnight-2026-12-30/joint.json'


def questions(data):
    rows = json.loads(data)
    if not isinstance(rows, list) or not 1 <= len(rows) <= 8:
        raise ValueError('Expected an array of 1–8 requests')
    result = []
    for row in rows:
        if isinstance(row, dict) and set(row) == {'passage', 'question'}:
            for text in row.values():
                need(isinstance(text, str), 'Expected text')
                validate_text(text)
            need('Question: ' not in row['question'] and '\n' not in row['question'], 'Expected one question')
            q = (
                'Answer the question using the passage.\n\nPassage: '
                + row['passage']
                + '\n\nQuestion: '
                + row['question']
            )
        else:
            item = parse(json.dumps([row]))[0]
            q = item['prompt'].rstrip()
            if 'choices' in item:
                q += '\n' + '\n'.join(f'{chr(65 + i)}. {c}' for i, c in enumerate(item['choices']))
                from .options import parse_options

                p = parse_options(q)
                need(p and p.texts == tuple(item['choices']), 'Conflicting option lists')
        result.append(q)
    return result


def checked_files():
    report = read(REPORT)['training']
    plan = read(TRAIN / 'plan.json')
    files = parent()
    need(
        sha(TRAIN / 'plan.json') == RECIPE['training'] == report['plan_sha256']
        and read(TRAIN / 'status.json')['status'] == 'completed'
        and not (TRAIN / 'STOP').exists(),
        'Training is not complete',
    )
    need(
        sha(WEIGHTS) == report['training']['weights']
        and sha(files.tokenizer) == plan['inputs'][str(files.tokenizer)],
        'Joint artifacts changed',
    )
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--seconds', type=int, default=60)
    args = parser.parse_args()
    try:
        need(0 < args.seconds <= 600, 'Invalid time budget')
        data = sys.stdin.buffer.read(65537)
        need(len(data) <= 65536, 'Request exceeds 64 KiB')
        requests = questions(data)
        gpu = args.device == 'gpu'
        deadline = time.monotonic() + args.seconds
        wall = time.time() + args.seconds
        next_check = 0

        def guard():
            nonlocal next_check
            if gpu and time.monotonic() >= next_check:
                admission()
                next_check = time.monotonic() + 2
            need(
                time.monotonic() < deadline and time.time() < wall and not (TRAIN / 'STOP').exists(),
                'Stopped or out of time',
            )

        with process_guard(), GPULease() if gpu else nullcontext():
            guard()
            files = checked_files()
            import mlx.core as mx

            from slm.model import ModelConfig

            from .joint_model import JointModel

            mx.set_default_device(mx.gpu if gpu else mx.cpu)
            if gpu:
                mx.set_memory_limit(12 * 2**30)
                mx.set_cache_limit(512 * 2**20)
            model = JointModel(ModelConfig(**files.config), RECIPE['depth'])
            model.load_weights(str(WEIGHTS))
            model.eval()
            mx.eval(model.parameters())
            outputs = batch(model, load_tokenizer(files), requests, guard)
            print(json.dumps(outputs, ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
