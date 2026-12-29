"""One fixed development comparison of three direct models. No independent panel access."""

import json
import math
from collections import Counter, defaultdict
from statistics import median

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import legacy_scorer, normalized
from screening.policy import score
from screening.prepare import DEV, encode, need
from slm.artifacts import load_tokenizer, resolve_model
from slm.breadth import EVALUATION_SOURCE_FAMILY
from tools.screen_report import pairs, read

from . import study_grounding as training
from .run import audit
from .study_exam import BASE, development

TRAIN = ROOT / 'runs/grounding-2026-12-29'
TRAIN_HASH = '757a27e8a760e8d120c690404342c37e0f667fe2e28bb2663600833c4928727e'
MODELS = ['original', *training.ARMS]
RECIPE = dict(
    seconds=900,
    phases=['grounding_eval'],
    models=MODELS,
    free=64,
    breadth=256,
    task_seconds=60,
    training=TRAIN_HASH,
)


def worker(phase):
    return 'fastcycle.grounding_eval_worker'


def files(arm):
    return training.parent() if arm == 'original' else resolve_model(TRAIN / arm, 'checkpoint-0001000')


def inputs(run):
    result = [
        ROOT / 'fastcycle' / n
        for n in (
            'study_grounding.py',
            'study_exam.py',
            'grounding_eval_worker.py',
            'adapter.py',
            'calculation.py',
            'evidence.py',
            'decoding.py',
            'select_worker.py',
            'selection.py',
        )
    ]
    result.extend(training.inputs(TRAIN))
    for arm in training.ARMS:
        result.extend([*files(arm).inputs, TRAIN / arm / 'trained.json', TRAIN / arm / 'steps.jsonl'])
    return result + [
        TRAIN / 'plan.json',
        TRAIN / 'status.json',
        TRAIN / 'authorization.json',
        TRAIN / 'performance/grounding/timings.json',
        BASE,
        DEV,
        ROOT / 'tools/diagnose_reference_pilot.py',
        run / 'generation.json',
    ]


def score_inputs(tok, item):
    result = []
    for prompt in item['prompts']:
        prefix = tok.encode('<bos><question>\n' + prompt + '\n<answer>\n').ids
        for option in item['options']:
            ids = encode(tok, prompt, option)[:-1]
            need(
                ids[: len(prefix)] == prefix
                and len(prefix) < len(ids) <= 1024
                and ids[-1] == tok.token_to_id('<eos>'),
                'Bad option boundary',
            )
            result.append((prefix, ids[len(prefix) :]))
    need(len(result) == 4, 'Invalid alternatives')
    return result


def generation():
    items = read(TRAIN / 'pairs.json')
    return dict(
        free=[p for item in items for p in item['prompts']], breadth=[t['prompt'] for t, _ in development()]
    )


def prepare(run):
    previous = audit(training, TRAIN, TRAIN_HASH)
    weights = {name: sha(files(name).weights) for name in MODELS}
    need(all(weights[arm] == v['weights'] for arm, v in previous['arms'].items()), 'Endpoint mismatch')
    tok = load_tokenizer(files('original'))
    prompts = generation()
    for task, values in prompts.items():
        need(
            all(
                len(tok.encode('<bos><question>\n' + q + '\n<answer>\n').ids) + RECIPE[task] <= 1024
                for q in values
            ),
            'Context overflow',
        )
    items = read(TRAIN / 'pairs.json')
    need(not set(prompts['free']).intersection(prompts['breadth']), 'Development overlap')
    need(
        len({normalized(item['prompts'][0].rpartition('Question: ')[0]) for item in items}) == len(items),
        'Repeated passage',
    )
    for item in items:
        need(
            len(item['prompts']) == len(item['options']) == 2
            and len({p.rpartition('Question: ')[0] for p in item['prompts']}) == 1,
            'Not a shared passage',
        )
        score_inputs(tok, item)
    need(
        len(items) == sum(previous['coverage']['development_pairs'].values())
        and len(set(prompts['free'])) == 2 * len(items),
        'Invalid pair count',
    )
    write(run / 'generation.json', prompts)
    return dict(
        questions=len(prompts['free']), pairs=len(items), breadth=len(prompts['breadth']), weights=weights
    )


def load(run, arm, task, count, meta):
    name = arm + '-' + task
    path = run / (name + '.jsonl')
    need(sha(path) == meta[name]['sha256'] and meta[name]['count'] == count, 'Journal drift')
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    need(len(rows) == count, 'Incomplete journal')
    for i, r in enumerate(rows):
        need(r['index'] == i and 0 <= r['seconds'] < RECIPE['task_seconds'], 'Order or timing mismatch')
        if task != 'assignment':
            n = r['generated_tokens']
            need(
                0 <= n <= r['token_budget'] == RECIPE[task]
                and 0 <= r['first_token_seconds'] <= r['seconds']
                and r['stop_reason'] == ('token_limit' if n == RECIPE[task] else 'special_token'),
                'Generation mismatch',
            )
    return rows


def assignment(row, order):
    scores = row['scores']
    need(
        len(scores) == len(row['lengths']) == 4
        and all(math.isfinite(x) for x in scores)
        and all(n > 0 for n in row['lengths']),
        'Invalid likelihoods',
    )
    a, b, c, d = [v / n for v, n in zip(scores, row['lengths'], strict=True)]
    return ((a + d) - (b + c)) * (1 - 2 * order)


def compare_passages(items, keys, answers, ranks, tok):
    sources = defaultdict(Counter)
    by_length = defaultdict(Counter)
    hits = []
    matches = []
    for i, (item, key, row) in enumerate(zip(items, keys, ranks, strict=True)):
        examples = score_inputs(tok, item)
        need(row['lengths'] == [len(y) for _, y in examples], 'Ranking drift')
        # Include EOS and the final newline, matching training eligibility.
        fits = max(len(x) + len(y) + 1 for x, y in examples) <= training.WIDTH
        length = by_length['within_256' if fits else 'over_256']
        j = key['order']
        need(j in (0, 1), 'Unknown key')
        margin = assignment(row, j)
        matches.append(int(margin > 0))
        group = sources[key['source']]
        group.update(passages=1, assignment=int(margin > 0), ties=int(margin == 0))
        values = []
        for k, r in enumerate(answers[2 * i : 2 * i + 2]):
            value = normalized(r['generated'])
            target = normalized(item['options'][k ^ j])
            other = normalized(item['options'][1 - (k ^ j)])
            full = r['stop_reason'] == 'special_token'
            correct = int(full and value == target)
            passage = normalized(item['prompts'][k].rpartition('Question: ')[0].split('\n\n', 1)[-1])
            group.update(
                questions=1,
                correct=correct,
                other_answer=int(full and value == other),
                passage_substring=int(bool(value) and full and value in passage),
                cutoffs=int(not full),
            )
            hits.append(correct)
            values.append(value)
        group.update(both=int(all(hits[-2:])), same_response=int(values[0] == values[1]))
        length.update(
            passages=1,
            questions=2,
            correct=sum(hits[-2:]),
            both=int(all(hits[-2:])),
            assignment=int(margin > 0),
        )
    total = Counter()
    for v in sources.values():
        total.update(v)
    return (
        dict(
            total=total,
            by_source=sources,
            by_length=by_length,
            median_first_token_ms=round(1000 * median(r['first_token_seconds'] for r in answers), 3),
        ),
        hits,
        matches,
    )


def breadth(dev, rows, scorer):
    families = defaultdict(Counter)
    hits = []
    for (task, _), r in zip(dev, rows, strict=True):
        row = dict(text=r['generated'], tokens=r['generated_tokens'], stop=r['stop_reason'])
        metrics = score(task, 'original', row, scorer)
        hit = metrics['correct']
        hits.append(hit)
        families[EVALUATION_SOURCE_FAMILY[task['source']]].update(
            tasks=1, correct=hit, cutoffs=metrics['cutoffs']
        )
    return dict(correct=sum(hits), tasks=len(hits), by_family=families), hits


def interval(keys, base, new):
    need(len(base) == len(new) == 2 * len(keys), 'Incomplete passages')
    rng = np.random.default_rng(20261231)
    diff = (np.array(new) - np.array(base)).reshape(-1, 2).sum(axis=1)
    draws = np.zeros(10000)
    for src in sorted({k['source'] for k in keys}):
        d = diff[[k['source'] == src for k in keys]]
        draws += rng.choice(d, (len(draws), len(d))).sum(axis=1)
    return np.round(np.percentile(draws * 100 / len(base), [2.5, 97.5]), 3).tolist()


def report(run, plan, timings):
    previous = audit(training, TRAIN, TRAIN_HASH)
    need(read(run / 'generation.json') == generation(), 'Prompt drift')
    items = read(TRAIN / 'pairs.json')
    dev = development()
    journals = read(run / 'journals.json')
    raw = {}
    for arm in MODELS:
        raw[arm] = dict(
            free=load(run, arm, 'free', 2 * len(items), journals),
            assignment=load(run, arm, 'assignment', len(items), journals),
            breadth=[r for _, r in dev]
            if arm == 'original'
            else load(run, arm, 'breadth', len(dev), journals),
        )
    keys = read(TRAIN / 'keys.json')
    tok = load_tokenizer(files('original'))
    scorer = legacy_scorer()
    outcomes = {}
    metrics = {}
    for arm, records in raw.items():
        reading, hits, matches = compare_passages(items, keys, records['free'], records['assignment'], tok)
        broad, regular = breadth(dev, records['breadth'], scorer)
        outcomes[arm] = dict(free=hits, assignment=matches, breadth=regular)
        metrics[arm] = dict(reading=reading, breadth=broad)
    need(metrics['original']['breadth']['correct'] == 293, 'Baseline changed')
    comparisons = {}
    for base, new in [('original', 'supervised'), ('original', 'contrastive'), ('supervised', 'contrastive')]:
        a, b = outcomes[base], outcomes[new]
        comparisons[new + '_vs_' + base] = dict(
            **{metric: pairs(a[metric], b[metric]) for metric in a},
            free_delta_pp_95pct=interval(keys, a['free'], b['free']),
        )
    meets = all(
        sum(outcomes['contrastive'][k]) >= sum(outcomes[base][k]) + (k != 'breadth')
        for base in ('original', 'supervised')
        for k in ('free', 'assignment', 'breadth')
    )
    return dict(
        training=previous, metrics=metrics, paired=comparisons, journals=journals, meets_criteria=meets
    )
