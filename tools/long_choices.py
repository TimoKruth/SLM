"""Post-hoc option diagnostics on nonpilot development only. No external answers."""

import json
from collections import Counter, defaultdict
from statistics import median

from benchmark_eval.storage import sha
from benchmark_eval.tasks import legacy_scorer
from fastcycle.options import parse_options
from fastcycle.study_long import ARMS, baseline, breadth, development, outputs
from screening.prepare import need
from tools.long_evidence import PLAN, RUN
from tools.screen_report import read


def analyze(dev, control, rows):
    scorer = legacy_scorer()
    _, base = breadth(dev, control, scorer)
    indices = [i for i, r in enumerate(control) if r['method'] == 'option']
    need(len(indices) == 723, 'Changed choice set')
    details = {}
    hits = {}
    for name, predictions in rows.items():
        _, answer = breadth(dev, predictions, scorer)
        hits[name] = answer
        sources = defaultdict(Counter)
        kinds = defaultdict(Counter)
        total = Counter()
        for i in indices:
            task = dev[i][0]
            options = parse_options(task['prompt'])
            text = predictions[i]['generated']
            need(predictions[i]['method'] == 'option' and text in options.answers, 'Wrong choice output')
            marker = dict(
                tasks=1,
                correct=answer[i],
                changed=int(text != control[i]['generated']),
                wins=int(answer[i] > base[i]),
                losses=int(answer[i] < base[i]),
            )
            for group in (total, sources[task['source']], kinds[options.kind]):
                group.update(marker)
        details[name] = dict(total=total, by_source=sources, by_kind=kinds)
    agreement = {}
    for label, models in [
        ('large', ['large1', 'large2']),
        ('small', ['small1', 'small2']),
        ('all', list(ARMS)),
    ]:
        agreement[label] = dict(
            common_losses=sum(base[i] == 1 and all(not hits[m][i] for m in models) for i in indices),
            common_gains=sum(base[i] == 0 and all(hits[m][i] for m in models) for i in indices),
            same_answer=sum(len({rows[m][i]['generated'] for m in models}) == 1 for i in indices),
        )
    return dict(models=details, agreement=agreement)


def gradient_summary(steps):
    result = {}
    for task in ('option', 'span', 'language'):
        norms = [r['norm'] for r in steps if r['task'] == task]
        need(all(0 <= v < float('inf') for v in norms), 'Invalid gradient norm')
        result[task] = dict(
            steps=len(norms), above_one=sum(v > 1 for v in norms), median=round(median(norms), 3)
        )
    return result


def diagnostic():
    need(
        sha(RUN / 'plan.json') == PLAN and read(RUN / 'status.json')['status'] == 'completed',
        'Incomplete study',
    )
    training = read(RUN / 'training.json')
    need(
        set(training) == set(ARMS) and sha(RUN / 'training.json') == read(RUN / 'endpoints.json')['training'],
        'Changed training records',
    )
    rows = {name: outputs(RUN / name / '1800.jsonl', 1021, training[name]['1800'])[0] for name in ARMS}
    results = analyze(development(), baseline(), rows)
    gradients = {}
    for name in ARMS:
        path = RUN / name / 'steps.jsonl'
        need(sha(path) == training[name]['steps'], 'Changed optimizer journal')
        gradients[name] = gradient_summary([json.loads(line) for line in path.read_bytes().splitlines()])
    return dict(**results, gradients=gradients)


if __name__ == '__main__':
    print(json.dumps(diagnostic(), indent=2, sort_keys=True, allow_nan=False))
