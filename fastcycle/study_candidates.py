"""Development comparison of independent, margin and residual option classifiers."""

import json
from collections import Counter

import numpy as np

from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import legacy_scorer, normalized
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import check_weights, pairs, read

from . import gap
from .candidate_model import POLICIES, base_scores, decision
from .option_data import SOURCES, records
from .options import encode_options, parse_options
from .study_exam import development
from .study_grounding_eval import breadth
from .study_joint import parent
from .study_options_eval import selected

RECIPE = dict(
    seconds=2400,
    phases=['candidates'],
    seeds=gap.SEEDS,
    per_source=512,
    epochs=4,
    batch=64,
    policies=POLICIES,
)


def worker(phase):
    return 'fastcycle.candidate_worker'


def inputs(run):
    return gap.common(['candidate_model', 'candidate_worker', 'study_options_eval']) + [
        run / 'examples.json',
        run / 'requests.json',
    ]


def prepare(run):
    gap.baseline()
    tok = load_tokenizer(parent())
    dev = selected(development(), tok)
    need(len(dev) == 723, 'Wrong development set')
    counts = Counter()
    groups = set()
    prompts = {normalized(p) for p in dev.values()}
    rows = []
    for src, r in records(30123100, 2500):
        p = r['prompt']
        if counts[src] >= RECIPE['per_source'] or r['group'] in groups or normalized(p) in prompts:
            continue
        parsed = parse_options(p)
        if not parsed or (y := parsed.target(r['answer'])) is None or not encode_options(tok, parsed):
            continue
        rows.append([p, y])
        groups.add(r['group'])
        prompts.add(normalized(p))
        counts[src] += 1
    need(sorted(counts) == SOURCES and len(rows) == len(groups) > 9000, 'Wrong training coverage')
    write(run / 'examples.json', rows)
    write(run / 'requests.json', list(dev.values()))
    return dict(training=len(rows), groups=len(groups), counts=counts, development=len(dev))


def winner(metrics):
    eligible = [k for k in POLICIES if min(metrics[k]['seeds']) >= metrics['base']['correct'] + 5]
    return max(eligible, key=lambda k: (min(metrics[k]['seeds']), sum(metrics[k]['seeds'])), default='base')


def report(run, plan, timings):
    gap.validate_run(run, plan)
    tok = load_tokenizer(parent())
    dev = development()
    questions = selected(dev, tok)
    need(list(questions.values()) == read(run / 'requests.json'), 'Changed prompts')
    base = [json.loads(line)['routed'] for line in (gap.EVAL / 'breadth.jsonl').read_bytes().splitlines()]
    result = read(run / 'final.json')
    need(sha(run / 'scores.npz') == result['scores'], 'Changed scores')
    n = plan['coverage']['training']
    steps = 4 * ((n + 63) // 64)
    need(
        timings['candidates']['observed_training_steps'] == steps * 8 and len(result['fits']) == 8,
        'Incomplete training',
    )
    for kind in POLICIES[:4]:
        for seed in gap.SEEDS:
            label = f'{kind}-{seed}'
            path = run / (label + '.safetensors')
            entry = result['fits'][label]
            need(
                sha(path) == entry['weights']
                and entry['steps'] == steps
                and entry['unique'] == n
                and entry['draws'] == 4 * n
                and np.isfinite(entry['loss']),
                'Endpoint mismatch',
            )
            check_weights(path)
    scorer = legacy_scorer()

    def evaluate(picks):
        rows = base.copy()
        for (i, p), j in zip(questions.items(), picks, strict=True):
            text = parse_options(p).answers[int(j)]
            rows[i] = dict(generated=text, generated_tokens=len(tok.encode(text).ids), stop_reason='option')
        summary, hits = breadth(dev, rows, scorer)
        return summary['correct'], [hits[i] for i in questions]

    with np.load(run / 'scores.npz', allow_pickle=False) as data:
        raw = base_scores(data['dual'], data['valid'])
        need(
            all(
                parse_options(p).answers[j] == base[i]['generated']
                for (i, p), j in zip(questions.items(), raw.argmax(1), strict=True)
            ),
            'Base drift',
        )
        count, control = evaluate(raw.argmax(1))
        need(count == 434, 'Changed score')
        metrics = {'base': dict(correct=count, options=sum(control))}
        for kind in POLICIES:
            k = kind.removesuffix('_gate')
            logits = [data[f'{k}-{s}'] for s in gap.SEEDS]
            need(all(a.shape == raw.shape and np.isfinite(a).all() for a in logits), 'Invalid logits')

            def picks(array):
                return decision(array, raw, k != kind)

            score, hits = evaluate(picks(np.mean(logits, axis=0)))
            metrics[kind] = dict(
                correct=score,
                options=sum(hits),
                seeds=[evaluate(picks(a))[0] for a in logits],
                paired=pairs(control, hits),
            )
        ordered = np.sort(raw, axis=1)
        close = int(np.sum(ordered[:, -1] - ordered[:, -2] < 0.8))
    return dict(
        coverage=plan['coverage'], training=result, metrics=metrics, selected=winner(metrics), close=close
    )
