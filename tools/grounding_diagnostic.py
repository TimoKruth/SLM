"""Exploratory replay of the supplied answer alternatives, one question at a time."""

import json
from collections import Counter

from fastcycle import study_grounding_eval as study
from fastcycle.run import audit
from screening.prepare import need
from tools.screen_report import read

EVAL_HASH = 'c296bd741d0b2561bf87fb27ed00c680cd6ac88bc9c7ca79b368ddaa4b418f28'
RUN = study.ROOT / 'runs/grounding-eval-2026-12-29'


def independent(keys, rows):
    totals = Counter()
    for key, row in zip(keys, rows, strict=True):
        order = key['order']
        margin = study.assignment(row, order)
        a, b, c, d = [s / n for s, n in zip(row['scores'], row['lengths'], strict=True)]
        # Positive differences favor the correct alternative for that question.
        first = (a - b) * (1 - 2 * order)
        second = (d - c) * (1 - 2 * order)
        same = first * second < 0
        totals.update(
            questions=2,
            correct=int(first > 0) + int(second > 0),
            both=int(first > 0 and second > 0),
            same_choice=int(same),
            ties=int(first == 0) + int(second == 0),
            joint_correct=int(margin > 0),
            joint_correct_despite_same_choice=int(margin > 0 and same),
        )
    return totals


def report():
    result = audit(study, RUN, EVAL_HASH)
    need(result == read(study.training.PROTOCOL.parent / 'aggregate.json'), 'Audit differs from publication')
    keys = read(study.TRAIN / 'keys.json')
    outputs = {}
    for arm in study.MODELS:
        rows = study.load(RUN, arm, 'assignment', len(keys), result['journals'])
        counts = independent(keys, rows)
        need(
            counts['joint_correct'] == result['metrics'][arm]['reading']['total']['assignment'],
            'Assignment drift',
        )
        outputs[arm] = counts
    return dict(exploratory=True, alternatives_supplied=True, models=outputs)


if __name__ == '__main__':
    print(json.dumps(report(), indent=2, sort_keys=True))
