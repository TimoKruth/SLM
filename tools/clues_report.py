"""Verify the sealed 98M trial and replay all schedules and scores without model inference."""

import json
import math
from types import SimpleNamespace

import numpy as np

from benchmark_eval.storage import sha
from fastcycle import clues_data as data
from fastcycle import study_clues as study
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.hundred_report import campaign
from tools.screen_report import check_weights, read, timestamp


def validate_fit(folder, stats, packed, rows):
    ids, mask = packed
    path = folder / 'adapter.safetensors'
    journal = folder / 'steps.jsonl'
    need(sha(path) == stats['adapter'] and sha(journal) == stats['journal'], 'Changed training artifact')
    check_weights(path)
    with path.open('rb') as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
    header.pop('__metadata__', None)
    need(
        len(header) == 36
        and sum(math.prod(v['shape']) for v in header.values()) == study.RECIPE['parameters'],
        'Wrong adapter size',
    )
    tokens = targets = 0
    schedule = data.schedule(rows, *study.ARMS[folder.name])
    with journal.open() as stream:
        for i, (line, index) in enumerate(zip(stream, schedule, strict=True), 1):
            step = json.loads(line)
            tokens += int(np.count_nonzero(ids[index, 1:]))
            targets += int(mask[index].sum())
            need(
                step['step'] == i and step['indices'] == index and step['lr'] == study.rate(i), 'Invalid step'
            )
            need(math.isfinite(step['loss']) and math.isfinite(step['norm']), 'Nonfinite step')
            need((step['tokens'], step['targets']) == (tokens, targets), 'Step exposure mismatch')
    need(
        i == stats['updates'] == study.RECIPE['updates']
        and tokens == stats['tokens']
        and targets == stats['targets'],
        'Fit exposure mismatch',
    )


def report():
    run = study.RUN
    policy = SimpleNamespace(**vars(study), PHASE='clues')
    plan, timing, info = campaign(policy)
    digest = info['plan_sha256']
    receipt = read(study.REPORT / 'preparation.json')
    auth = read(run / 'authorization.json')
    need(
        receipt['coverage'] == plan['coverage']
        and receipt['start'] == info['started']
        and receipt['deadline'] == timestamp(auth['deadline']),
        'Wrong receipt',
    )
    need(
        timing['observed_training_steps'] == len(study.ARMS) * study.RECIPE['updates'], 'Step count mismatch'
    )
    lock = read(run / 'locked.json')
    need(auth['start'] < lock['at'] <= read(run / 'status.json')['heartbeat'], 'Invalid seal')
    costs = read(run / 'cost.json')
    need(set(costs) == set(study.ARMS) | {'parent'}, 'Missing endpoint')
    rows = read(run / 'training.json')
    packed = data.pack(load_tokenizer(study.parent()), rows)
    for name in study.ARMS:
        validate_fit(run / name, costs[name], packed, rows)
    need(len({costs[name]['targets'] for name in study.ARMS}) == 1, 'Mismatched target counts')
    result = study.score(run, plan, digest)
    need(result == read(run / 'results.json'), 'Score drift')
    return dict(
        **info,
        **result,
        coverage=plan['coverage'],
        costs=costs,
        locked=sha(run / 'locked.json'),
        updates=timing['observed_training_steps'],
        responses=sum(plan['coverage']['counts'].values()) * len(costs),
    )


if __name__ == '__main__':
    print(json.dumps(report(), allow_nan=False, indent=2, sort_keys=True))
