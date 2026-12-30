"""Explicit, read-only local inference with the audited experimental joint endpoint."""

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from screening.prepare import need
from slm.artifacts import load_tokenizer
from slm.chat import validate_text
from slm_perf.gpu_lease import GPULease

from .admission import admission
from .answer import parse
from .choice_details import annotated
from .compact import MODES, restore
from .cpu_weights import expand
from .joint_artifact import COMPACT, PROFILES, adapter_files, bundled, local, package, sources
from .joint_batch import batch
from .joint_inference import method
from .packed import WINDOW, packed
from .route_adapter import compose
from .study_joint_eval import RECIPE, TRAIN
from .supervised import process_guard


def unique(pairs):
    row = dict(pairs)
    need(len(row) == len(pairs), 'Duplicate fields')
    return row


def requests_from(data, maximum=8):
    rows = json.loads(data, object_pairs_hook=unique)
    if not isinstance(rows, list) or not 1 <= len(rows) <= maximum:
        raise ValueError(f'Expected an array of 1–{maximum} requests')
    result = []
    for row in rows:
        expected = None
        if isinstance(row, dict) and set(row) == {'passage', 'question'}:
            expected = 'span'
            for text in row.values():
                need(isinstance(text, str), 'Expected text')
                validate_text(text)
            need(
                'Question: ' not in row['question']
                and len(row['question'].splitlines()) == 1
                and row['question'] == row['question'].strip(),
                'Expected one question',
            )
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
                expected = 'option'
                q += '\n' + '\n'.join(f'{chr(65 + i)}. {c}' for i, c in enumerate(item['choices']))
                from .options import parse_options

                p = parse_options(q)
                need(p and p.texts == tuple(item['choices']), 'Conflicting option lists')
        need(
            q.isprintable() or all(c.isprintable() or c in '\r\n\t' or ord(c) > 159 for c in q),
            'Control characters in question',
        )
        q.encode('utf-8')
        result.append((q, expected))
    return result


def questions(data):
    return [q for q, _ in requests_from(data)]


def verify_routes(tok, requests):
    for q, expected in requests:
        if expected is not None:
            need(method(tok, q) == expected, 'Requested answer format does not fit the model')
    return [q for q, _ in requests]


def describe(row):
    """Keep the original text, including an abstention or an incomplete reply."""
    status = 'limited' if row['limited'] else 'answered' if row['text'].strip() else 'empty'
    return dict(row, status=status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--precision', choices=MODES)
    parser.add_argument('--bundle', type=Path)
    parser.add_argument(
        '--adapters', choices=PROFILES, help='Select private residuals. Bundles declare their own profile.'
    )
    parser.add_argument('--packed', action='store_true', help='Group up to 128 inputs for offline throughput')
    parser.add_argument(
        '--expand-cpu', action='store_true', help='Use more memory for dense CPU math on int8 or int4 files'
    )
    parser.add_argument(
        '--choice-details',
        action='store_true',
        help='Include zero-based selection, runner-up, margin and order agreement',
    )
    parser.add_argument('--seconds', type=int, default=60)
    args = parser.parse_args()
    try:
        need(0 < args.seconds <= 600, 'Invalid time budget')
        cap = 2**20 if args.packed else 65536
        data = sys.stdin.buffer.read(cap + 1)
        need(len(data) <= cap, 'Request exceeds byte limit')
        requests = requests_from(data, WINDOW if args.packed else 8)
        profile = args.adapters or 'none'
        mode = args.precision or 'fp32'
        roots = [args.bundle] if args.bundle else [TRAIN, *sources(profile)]
        if not args.bundle and mode != 'fp32':
            roots.append(COMPACT)
        gpu = args.device == 'gpu'
        need(not (gpu and args.expand_cpu), 'Expansion is CPU only')
        deadline = time.monotonic() + args.seconds
        wall = time.time() + args.seconds
        next_check = 0

        def guard():
            nonlocal next_check
            if gpu and time.monotonic() >= next_check:
                admission()
                next_check = time.monotonic() + 2
            need(
                time.monotonic() < deadline
                and time.time() < wall
                and not any((root / 'STOP').exists() for root in roots),
                'Stopped or out of time',
            )

        with process_guard(), GPULease() if gpu else nullcontext():
            guard()
            if args.bundle:
                files, mode, extras = bundled(args.bundle, args.precision, args.adapters)
            else:
                package(mode, profile)
                files = local(mode)
                extras = adapter_files(profile)
            need(not args.expand_cpu or mode in ('int4', 'int8'), 'Expansion requires a quantized model')
            tok = load_tokenizer(files)
            prompts = verify_routes(tok, requests)
            guard()
            import mlx.core as mx

            from slm.model import ModelConfig

            mx.set_default_device(mx.gpu if gpu else mx.cpu)
            if gpu:
                mx.set_memory_limit(12 * 2**30)
                mx.set_cache_limit(512 * 2**20)
            model = restore(ModelConfig(**files.config), RECIPE['depth'], mode, files.weights)
            if args.expand_cpu:
                expand(model, guard)
            if extras:
                model = compose(model, *extras)
            answer = packed if args.packed else batch
            outputs = (
                annotated(answer, model, tok, prompts, guard)
                if args.choice_details
                else answer(model, tok, prompts, guard)
            )
            print(json.dumps([describe(row) for row in outputs], ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
