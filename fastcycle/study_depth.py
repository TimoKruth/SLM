"""Paired fixed-update growth experiment, with development-only evaluation."""

import json
import random
from collections import Counter, defaultdict

import numpy as np

from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import legacy_scorer, normalized
from screening.prepare import DATA, encode, need
from slm.artifacts import load_tokenizer
from tools.screen_report import check_weights, pairs, read

from . import gap
from .align_data import loss_mask
from .study_compact import outputs
from .study_exam import development
from .study_fallback import short
from .study_grounding_eval import breadth
from .study_joint import PARAMETERS, parent
from .worked import trace, verified

RECIPE = dict(
    seconds=3600,
    phases=['depth'],
    seeds=gap.SEEDS,
    layers=[12, 26, 48],
    updates=300,
    batch=4,
    width=192,
    lr=8e-6,
    check_every=100,
)
SOURCES = ['gsm8k', 'math', 'tabmwp', 'triviaqa', 'sciq', 'go_emotions', 'snli', 'squad']


def worker(phase):
    return 'fastcycle.depth_worker'


def inputs(run):
    return gap.common(['depth_worker', 'study_fallback', 'study_compact', 'worked']) + [
        run / 'prompts.json',
        *(run / f'{s}.npy' for s in gap.SEEDS),
    ]


def sample(pool, tok, held, prompts, seed):
    rng = random.Random(seed)
    used = set()
    counts = Counter()
    width = RECIPE['width']
    data = np.zeros((2, RECIPE['updates'], 4, width), dtype=np.uint16)
    pools = {s: list(rows) for s, rows in pool.items()}
    for rows in pools.values():
        rng.shuffle(rows)
    for i in range(RECIPE['updates']):
        for j, src in enumerate(
            (
                'gsm8k',
                ('math', 'tabmwp')[i % 2],
                ('sciq', 'triviaqa')[i % 2],
                ('snli', 'squad', 'go_emotions')[i % 3],
            )
        ):
            while pools[src]:
                group, p, a = pools[src].pop()
                q = normalized(p)
                if group in held or q in prompts or q in used:
                    continue
                ids = encode(tok, p, a)
                if len(ids) > width:
                    continue
                data[0, i, j, : len(ids)] = ids
                data[1, i, j, : len(ids)] = loss_mask(ids, tok)
                used.add(q)
                counts[src] += 1
                break
            else:
                raise ValueError('Insufficient training examples for ' + src)
    return data, dict(
        counts=counts,
        unique_questions=len(used),
        draws=sum(counts.values()),
        targets=int(data[1].sum()),
        tokens=int(np.count_nonzero(data[0, :, :, 1:])),
    )


def baseline():
    return [json.loads(line)['routed'] for line in (gap.EVAL / 'breadth.jsonl').read_bytes().splitlines()]


def prepare(run):
    gap.baseline()
    tok = load_tokenizer(parent())
    pool = defaultdict(list)
    held = set()
    prompts = set()
    for name in ('confirmation.jsonl', 'records.jsonl'):
        with (DATA / name).open() as stream:
            for line in stream:
                row = json.loads(line)
                src = row['source']
                if row['split'] != 'train':
                    held.add(row['group'])
                    prompts.add(normalized(row['prompt']))
                elif src in SOURCES:
                    need(name == 'records.jsonl' and row['original_split'] == 'train', 'Wrong split')
                    answer = trace(row['answer']) if src == 'gsm8k' else short(row)
                    if answer:
                        pool[src].append((row['group'], row['prompt'], answer))
    coverage = {}
    for seed in gap.SEEDS:
        data, stats = sample(pool, tok, held, prompts, seed)
        np.save(run / f'{seed}.npy', data, allow_pickle=False)
        coverage[str(seed)] = stats
    questions = [t['prompt'] for t, _ in development()]
    rows = baseline()
    probe = [
        i
        for method in ('option', 'span')
        for i in [i for i, r in enumerate(rows) if r['method'] == method][:32]
    ]
    need(len(questions) == 1021 and len(probe) == 64, 'Development drift')
    write(run / 'prompts.json', dict(questions=questions, probe=probe))
    return dict(training=coverage, development=len(questions), probe=len(probe))


def parameters(layers):
    return PARAMETERS + (layers - 12) * (4 * 768**2 + 3 * 768 * 2048 + 2 * 768)


def report(run, plan, timings):
    gap.validate_run(run, plan)
    dev = development()
    prompts = read(run / 'prompts.json')
    need(prompts['questions'] == [t['prompt'] for t, _ in dev], 'Question drift')
    base = baseline()
    scorer = legacy_scorer()
    summary, control = breadth(dev, base, scorer)
    need(summary['correct'] == 434, 'Changed control')
    results = {}
    meta = read(run / 'final.json')
    need(timings['depth']['observed_training_steps'] == 1800 and len(meta) == 6, 'Incomplete campaign')

    def grouped(rows, hits):
        groups = defaultdict(Counter)
        for (t, _), r, b, hit, old in zip(dev, rows, base, hits, control, strict=True):
            need(b['method'] == r['method'], 'Route drift')
            for k in (t['source'], r['method']):
                groups[k].update(
                    tasks=1,
                    correct=hit,
                    wins=int(hit > old),
                    losses=int(hit < old),
                    empty=int(not r['generated'].strip()),
                    limited=int(r['stop_reason'] == 'token_limit'),
                )
        return groups

    for layers in RECIPE['layers']:
        for seed in gap.SEEDS:
            label = f'{layers}-{seed}'
            folder = run / label
            m = meta[label]
            weights = folder / 'model.safetensors'
            train = plan['coverage']['training'][str(seed)]
            steps = read(folder / 'steps.json')
            need(
                sha(weights) == m['weights']
                and m['parameters'] == parameters(layers)
                and sha(folder / 'steps.json') == m['steps']
                and len(steps) == 300
                and all(np.isfinite(s['loss']) and s['step'] == i for i, s in enumerate(steps, 1))
                and steps[-1]['tokens'] == train['tokens']
                and steps[-1]['targets'] == train['targets'],
                'Endpoint drift',
            )
            check_weights(weights)
            probes = {}
            for i in (100, 200):
                indices = prompts['probe']
                rows, _ = outputs(folder / f'{i}.jsonl', len(indices), m[str(i)])
                probes[str(i)] = breadth([dev[j] for j in indices], rows, scorer)[0]['correct']
            rows, elapsed = outputs(folder / '300.jsonl', len(dev), m['300'])
            score, hits = breadth(dev, rows, scorer)
            probes['300'] = sum(hits[j] for j in prompts['probe'])
            results[label] = dict(
                **m,
                score=score,
                by_group=grouped(rows, hits),
                paired=pairs(control, hits),
                probe_correct=probes,
                valid_traces=sum(verified(r['generated']) for r in rows),
                mean_last_loss=float(np.mean([r['loss'] for r in steps[-50:]])),
                tokens_per_second=round(train['tokens'] / m['train_seconds'], 2),
                inference_seconds=round(elapsed, 3),
                answers_per_second=round(len(rows) / elapsed, 2),
            )
    return dict(
        coverage=plan['coverage'],
        base=summary,
        base_groups=grouped(base, control),
        base_probe=sum(control[j] for j in prompts['probe']),
        results=results,
    )
