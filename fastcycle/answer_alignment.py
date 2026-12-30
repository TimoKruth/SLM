"""Read-only development diagnostic. Reassign entire predictions within each source."""

import json
from collections import Counter, defaultdict

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import legacy_scorer
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from .study_exam import development
from .study_fallback import joint, select
from .study_grounding_eval import breadth
from .study_joint_speed import EVAL, EVIDENCE

RUN = ROOT / 'runs/fallback-2026-12-30'
EVIDENCE_ADAPTER = ROOT / 'reports/overnight-2026-12-30/fallback.json'
ARITHMETIC = ('gsm8k', 'math', 'tabmwp')
DRAWS = 10000


def distribution(a):
    observed = int(np.trace(a))
    return dict(correct=observed, expected_if_shuffled=round(float(a.sum() / len(a)), 4))


def paired_shuffle(matrices, seed=30122032):
    """Shuffle response pairs together, without moving them across sources."""
    rng = np.random.default_rng(seed)
    simulated = np.zeros(DRAWS, dtype=np.int64)
    observed = 0
    for name in sorted(matrices):
        a, b = matrices[name]
        need(a.ndim == 2 and a.shape == b.shape and a.shape[0] == a.shape[1] > 0, 'Expected square matrices')
        diff = b.astype(np.int64) - a.astype(np.int64)
        observed += int(diff.trace())
        indices = np.arange(len(a))
        orders = rng.permuted(np.broadcast_to(indices, (DRAWS, len(a))), axis=1)
        simulated += diff[indices, orders].sum(axis=1)
    return dict(
        observed_gain=observed,
        mean_shuffled_gain=round(float(simulated.mean()), 4),
        central_95pct_shuffled=np.quantile(simulated, [0.025, 0.975], method='inverted_cdf').tolist(),
        draws_ge_observed=int(np.count_nonzero(simulated >= observed)),
        draws=DRAWS,
    )


def report():
    evidence = read(EVIDENCE_ADAPTER)
    need(
        sha(RUN / 'plan.json') == evidence['plan_sha256']
        and sha(RUN / 'answers.jsonl') == evidence['training']['answers']
        and sha(EVAL / 'breadth.jsonl') == read(EVIDENCE)['journals']['breadth']['sha256'],
        'Changed inputs',
    )
    dev = development()
    indices = select(load_tokenizer(joint.training.parent()))
    need(read(RUN / 'prompts.json') == list(indices.values()), 'Unknown requests')
    baseline = [json.loads(line)['routed'] for line in (EVAL / 'breadth.jsonl').read_bytes().splitlines()]
    adapter = [json.loads(line) for line in (RUN / 'answers.jsonl').read_bytes().splitlines()]
    grouped = defaultdict(list)
    for j, (index, row) in enumerate(zip(indices, adapter, strict=True)):
        need(row['index'] == j, 'Order drift')
        grouped[dev[index][0]['source']].append((dev[index], baseline[index], row))
    scorer = legacy_scorer()
    summary = {}
    matrices = {}
    for source, samples in sorted(grouped.items()):
        tasks, original, candidate = zip(*samples, strict=True)
        summary[source] = dict(tasks=len(samples))
        matrices[source] = []
        for mode, rows in [('joint', original), ('adapter', candidate)]:
            # One column per saved response, scored against every question in the source.
            m = np.array([breadth(tasks, [r] * len(tasks), scorer)[1] for r in rows], dtype=np.int64).T
            matrices[source].append(m)
            counts = Counter(r['generated'].strip().casefold() for r in rows)
            result = distribution(m)
            need(
                result['correct'] == evidence['metrics'][mode]['by_source'][source]['correct'], 'Score drift'
            )
            summary[source][mode] = dict(**result, distinct=len(counts), most_frequent=max(counts.values()))
    return dict(
        plan_sha256=evidence['plan_sha256'],
        by_source=summary,
        arithmetic=paired_shuffle({s: matrices[s] for s in ARITHMETIC}),
        all_fallback=paired_shuffle(matrices),
    )


if __name__ == '__main__':
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
