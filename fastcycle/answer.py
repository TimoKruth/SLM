"""Answer a small JSON batch locally using the September model and optional explicit choices."""

import argparse
import json
import sys
import time
from contextlib import nullcontext

from benchmark_eval.storage import sha
from benchmark_eval.tasks import extract, prompt_for
from screening.prepare import CHECKPOINT, CHECKPOINT_SHA256, DATA, MODEL, need, original_inputs, verify_inputs
from slm.artifacts import resolve_model
from slm.chat import Chat, validate_text
from slm_perf.gpu_lease import GPULease

from .adapter import predict, split_request
from .admission import admission
from .decoding import decode
from .evidence import SOURCES, Evidence, records
from .evidence import files as train_files
from .select_worker import score_batch
from .selection import choose


def parse(payload):
    rows = json.loads(payload)
    need(isinstance(rows, list) and 1 <= len(rows) <= 8, 'Supply an array of 1–8 requests')
    for item in rows:
        need(
            isinstance(item, dict) and set(item) in ({'prompt'}, {'prompt', 'choices'}),
            'Expected prompt and optional choices',
        )
        need(isinstance(item['prompt'], str), 'Prompt must be text')
        validate_text(item['prompt'])
        if 'choices' in item:
            choices = item['choices']
            need(isinstance(choices, list) and 2 <= len(choices) <= 8, 'Supply 2–8 choices')
            for choice in choices:
                need(
                    isinstance(choice, str) and len(choice.splitlines()) == 1 and choice == choice.strip(),
                    'Expected single-line options without surrounding whitespace',
                )
                validate_text(choice)
            need(len({' '.join(c.casefold().split()) for c in choices}) == len(choices), 'Duplicate choices')
    return rows


def answer(chat, rows, guard):
    tok = chat.tokenizer
    model = chat.model
    limit = model.config.context
    result = [None] * len(rows)
    free = []
    ranked = []
    for i, item in enumerate(rows):
        prompt = item['prompt'].rstrip()
        choices = item.get('choices')
        if choices:
            prompt += '\n' + '\n'.join(f'{chr(65 + j)}. {c}' for j, c in enumerate(choices))
        prefix = '<bos><question>\n' + prompt + '\n<answer>\n'
        ids = tok.encode(prefix).ids
        if not choices:
            need(len(ids) + chat.maximum <= limit, 'Not enough context for answer budget')
            free.append((i, ids))
            continue
        examples = []
        for c in choices:
            full = tok.encode(prefix + c + '<eos>').ids
            need(full[: len(ids)] == ids and len(ids) < len(full) <= limit, 'Option does not fit context')
            examples.append((ids, full[len(ids) :]))
        ranked.append((i, examples))
    for i, examples in ranked:
        guard()
        scores = score_batch(model, examples)
        j = choose(scores, [len(target) for _, target in examples], True)
        result[i] = dict(method='ranked', option=chr(65 + j), text=rows[i]['choices'][j])
    if free:
        stops = {tok.token_to_id(t) for t in ('<eos>', '<bos>', '<pad>', '<question>')}
        decoded = decode(model, [ids for _, ids in free], chat.maximum, guard, stops)
        for (i, _), ids in zip(free, decoded, strict=True):
            result[i] = dict(
                method='greedy', text=tok.decode(ids), tokens=len(ids), limited=len(ids) == chat.maximum
            )
    guard()
    return result


def assisted_request(row):
    prompt = row['prompt']
    if split_request(prompt)[1] is not None:
        need('choices' not in row, 'Do not add choices after a final-answer instruction')
        return prompt
    if 'choices' in row:
        prompt += '\n' + '\n'.join(f'{chr(65 + i)}. {c}' for i, c in enumerate(row['choices']))
    return prompt_for(dict(kind='text', prompt=prompt))


def assisted_answers(chat, rows, guard, evidence):
    results = []
    for row in rows:
        result = predict(chat.model, chat.tokenizer, assisted_request(row), evidence, guard)
        results.append(
            dict(
                text=extract(result['answer']) or result['answer'],
                method=result['method'],
                assistance=result['assistance'],
                native=result['native'],
                answer=result['answer'],
                seconds=result['seconds'],
            )
        )
    return results


def train_evidence(chat, tokenizer_path):
    inputs = original_inputs()
    paths = [str(p) for source in SOURCES for p in train_files(source)]
    need(
        all(p in inputs for p in paths) and sha(tokenizer_path) == inputs.get(str(DATA / 'tokenizer.json')),
        'Training inputs or tokenizer changed',
    )
    verify_inputs({p: inputs[p] for p in paths})
    return Evidence(*(records(chat.tokenizer, s) for s in SOURCES))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument(
        '--max-tokens', type=int, help='Greedy token cap (128 by default, fixed at 256 with --assist)'
    )
    parser.add_argument(
        '--assist',
        action='store_true',
        help='Use the audited question adapter, local training index and calculation helpers',
    )
    parser.add_argument('--seconds', type=int, default=60)
    args = parser.parse_args()
    try:
        if args.assist:
            need(args.max_tokens in (None, 256), 'Assisted mode uses a fixed 256-step ceiling')
        if args.max_tokens is None:
            args.max_tokens = 256 if args.assist else 128
        need(0 < args.seconds <= 600 and 0 < args.max_tokens < 1024, 'Invalid limits')
        data = sys.stdin.buffer.read(65537)
        need(len(data) <= 65536, 'Request exceeds 64 KiB')
        rows = parse(data)
        gpu = args.device == 'gpu'
        deadline = time.monotonic() + args.seconds
        next_check = 0

        def guard():
            nonlocal next_check
            if gpu and time.monotonic() >= next_check:
                admission()
                next_check = time.monotonic() + 2
            if time.monotonic() >= deadline:
                raise TimeoutError('Batch deadline reached')

        with GPULease() if gpu else nullcontext():
            guard()
            files = resolve_model(MODEL, CHECKPOINT.parent.name)
            need(sha(files.weights) == CHECKPOINT_SHA256, 'Default weights changed')
            import mlx.core as mx

            mx.set_default_device(mx.gpu if gpu else mx.cpu)
            chat = Chat(files, args.max_tokens, args.seconds, remember=False)
            if args.assist:
                guard()
                evidence = train_evidence(chat, files.tokenizer)
                guard()
                output = assisted_answers(chat, rows, guard, evidence)
            else:
                output = answer(chat, rows, guard)
            print(json.dumps(output, ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
