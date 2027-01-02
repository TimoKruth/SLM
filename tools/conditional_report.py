"""Reconstruct the conditional math panel, stream choices, optimizer and scores on CPU."""

import json

from fastcycle import study_conditional as study
from fastcycle.conditional_worker import stream
from tools.blank_report import paired_report
from tools.rival_report import gates


def decision(scores, losses, previous):
    advance = gates(scores, losses, previous)
    empty = scores['98m']['empty']
    advance['98m'] &= empty['end']['full_minus_empty'] > empty['start']['full_minus_empty']
    return advance


def report():
    return paired_report(study, stream, decision)


if __name__ == '__main__':
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
