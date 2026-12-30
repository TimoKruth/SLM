"""Descriptive development-only paired intervals and arithmetic checks on saved answers."""

import json

from benchmark_eval.tasks import legacy_scorer
from fastcycle import gap
from fastcycle.study_blind import delta
from fastcycle.study_depth import RECIPE, baseline, breadth, development, outputs, verified
from screening.prepare import need
from tools.screen_report import read


def diagnostic():
    report = read(gap.REPORTS / 'depth.json')
    run = gap.ROOT / 'runs/depth-gap-2026-12-30'
    dev = development()
    sources = [task['source'] for task, _ in dev]
    scorer = legacy_scorer()
    summary, control = breadth(dev, baseline(), scorer)
    need(summary == report['base'], 'Control drift')
    hits = {}
    checks = {}
    comparisons = {}
    for seed in gap.SEEDS:
        for layers in RECIPE['layers']:
            label = f'{layers}-{seed}'
            item = report['results'][label]
            rows, _ = outputs(run / label / '300.jsonl', len(dev), item['300'])
            score, hits[label] = breadth(dev, rows, scorer)
            need(score == item['score'], 'Score mismatch')
            valid = [i for i, r in enumerate(rows) if verified(r['generated'])]
            need(len(valid) == item['valid_traces'], 'Arithmetic count mismatch')
            checks[label] = dict(
                equations_consistent=len(valid), also_correct=sum(hits[label][i] for i in valid)
            )
            comparisons[label + '_vs_base'] = delta(sources, control, hits[label])
            if layers != 12:
                comparisons[label + '_vs_12'] = delta(sources, hits[f'12-{seed}'], hits[label])
    return dict(paired=comparisons, checks=checks)


if __name__ == '__main__':
    print(json.dumps(diagnostic(), indent=2, sort_keys=True, allow_nan=False))
