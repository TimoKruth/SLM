"""Four-way conditional arithmetic recognition. No candidate list is included in the prompt."""

import math
import random
from collections import Counter, defaultdict

from arithmetic.campaign import checkpoints
from arithmetic.suite import FORMATS, problems, prompt
from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from screening.prepare import need
from slm.artifacts import load_tokenizer, resolve_model, validate_weights
from tools.screen_report import read

RECIPE = dict(seconds=480, phases=['base', 'A', 'B', 'E'], seed=20261230, batch=32, choices=4)
CONTROL = 'Solve this math problem.\n\nGive only the final number.'


def worker(phase):
    return 'fastcycle.recognize_worker'


def inputs(run):
    result = [
        ROOT / 'fastcycle/recognize_worker.py',
        ROOT / 'reports/recognition-2026-12-29/PROTOCOL.md',
        ROOT / 'reports/wording-2026-12-29/aggregate.json',
        run / 'cases.json',
    ]
    for path, expected in checkpoints().values():
        files = resolve_model(path.parent.parent, path.parent.name)
        need(sha(path) == expected and validate_weights(files) == 97536768, 'Checkpoint drift')
        result.extend(files.inputs)
    return result


def cases(tok):
    rng = random.Random(RECIPE['seed'])
    lengths = {n: len(tok.encode(str(n)).ids) for n in range(2, 145)}
    rows = []
    for key, op, pair in problems():
        for i, (x, y, z) in enumerate(pair):
            # Each key has a distinct operand distractor and two plausible numeric alternatives.
            operand = min(
                rng.sample([x, y], 2), key=lambda n: (lengths[n] != lengths[z], len(str(n)) != len(str(z)))
            )
            candidates = [n for n in lengths if n not in (x, y, z)]
            rng.shuffle(candidates)
            candidates.sort(key=lambda n: (lengths[n] != lengths[z], len(str(n)) != len(str(z)), abs(n - z)))
            options = [z, operand, *rng.sample(candidates[:12], 2)]
            rng.shuffle(options)
            for style in FORMATS:
                rows.append(
                    dict(
                        key=key,
                        index=i,
                        op=op,
                        style=style,
                        question=prompt(op, style, x, y),
                        options=options,
                        answer=z,
                        operand=operand,
                    )
                )
    return rows


def encode(tok, question, value):
    prefix = tok.encode('<bos><question>\n' + question + '\n<answer>\n').ids
    target = tok.encode(str(value) + '<eos>').ids
    need(len(prefix) + len(target) <= 1024 and len(target) <= 3, 'Invalid allocation')
    return prefix, target


def prepare(run):
    files = resolve_model(checkpoints()['base'][0].parent.parent, 'checkpoint-0215720')
    tok = load_tokenizer(files)
    rows = cases(tok)
    write(run / 'cases.json', rows)
    matched = sum(len({len(encode(tok, r['question'], v)[1]) for v in r['options']}) == 1 for r in rows)
    need(len(rows) == 512, 'Missing questions')
    return dict(
        items=len(rows), same_token_count=matched, weights={a: d for a, (_, d) in checkpoints().items()}
    )


def analyze(rows, scores):
    groups = defaultdict(Counter)
    paired = defaultdict(list)
    for r, s in zip(rows, scores, strict=True):
        raw, prior = s
        need(len(raw) == len(prior) == 4 and all(math.isfinite(x) for x in raw + prior), 'Invalid likelihood')
        for mode, values in [
            ('conditional', raw),
            ('no_question', prior),
            ('adjusted', [a - b for a, b in zip(raw, prior, strict=True)]),
        ]:
            best = max(values)
            chosen = r['options'][values.index(best)] if values.count(best) == 1 else None
            ok = chosen == r['answer']
            for group in ('overall', r['op'], r['style']):
                groups[mode + '/' + group].update(
                    items=1, correct=int(ok), operand=int(chosen == r['operand']), ties=int(chosen is None)
                )
            paired[mode, r['key'], r['style']].append(ok)
    for (mode, key, style), hits in paired.items():
        need(len(hits) == 2, 'Missing pair')
        for group in ('overall', key.split('-')[0], style):
            groups[mode + '/' + group].update(pairs=1, both=int(all(hits)))
    return groups


def report(run, plan, timings):
    rows = read(run / 'cases.json')
    result = {}
    for arm in RECIPE['phases']:
        raw = run / (arm + '.json')
        info = read(run / (arm + '.verified.json'))
        need(
            info['sha256'] == sha(raw) and info['weights'] == plan['coverage']['weights'][arm],
            'Evidence drift',
        )
        scores = read(raw)
        result[arm] = dict(metrics=analyze(rows, scores), **info)
    return dict(arms=result)
