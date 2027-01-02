"""Audit frozen math inputs, streams and optimizer state on CPU without grading."""

import json
from functools import partial

from fastcycle import study_conditional as study
from fastcycle.conditional_worker import stream
from tools.retention_report import reconstruct_streams
from tools.retention_stop import audit_prefix
from tools.rival_report import gates


def decision(scores, losses, previous):
    advance = gates(scores, losses, previous)
    empty = scores['98m']['empty']
    advance['98m'] &= empty['end']['full_minus_empty'] > empty['start']['full_minus_empty']
    return advance


def report():
    return audit_prefix(
        study, partial(reconstruct_streams, study, stream), reason='Mains required', saves=1, probe600=False
    )


if __name__ == '__main__':
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
