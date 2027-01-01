"""Audit the sealed matched-input trial on CPU, including the masking intervention."""

import json
import math

import numpy as np

from benchmark_eval.storage import sha
from fastcycle import interleave_data as data
from fastcycle import study_interleave as study
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.hundred_report import campaign
from tools.screen_report import check_weights, read, timestamp


def report():
    run = study.RUN
    plan, timing, info = campaign(study)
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
    need(set(costs) == set(study.ARMS) | {'parent'}, 'Incomplete training')
    rows = read(run / 'training.json')
    prompts = read(run / 'requests.json')
    labels = read(run / 'labels.json')
    retired = read(run / 'retire.json')
    need(
        len(retired)
        == len({g for g, _ in retired})
        == len({data.base.key(p) for _, p in retired})
        == receipt['coverage']['retired'],
        'Repeated question',
    )
    need([p for g, p in retired] == prompts + [p for p, a in rows[2 * data.SIZE :]], 'Reservation drift')
    need(receipt['retire_sha256'] == sha(run / 'retire.json'), 'Wrong inventory hash')
    need(
        rows[: 2 * data.SIZE] == [[p, a] for p, a in zip(prompts, labels, strict=True)][: 2 * data.SIZE],
        'Practice drift',
    )
    ids, mask = data.pack(load_tokenizer(study.prior.parent()), rows)
    for name, (kind, seed) in study.ARMS.items():
        stats = costs[name]
        path = run / name / 'adapter.safetensors'
        journal = run / name / 'steps.jsonl'
        need(sha(path) == stats['adapter'] and sha(journal) == stats['journal'], 'Changed artifacts')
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
        with journal.open() as stream:
            for i, (line, index) in enumerate(zip(stream, data.schedule(seed), strict=True), 1):
                step = json.loads(line)
                tokens += int(np.count_nonzero(ids[index, 1:]))
                targets += int(mask[index[:4] if kind == 'control' else index].sum())
                need(
                    step['step'] == i and step['indices'] == index and step['lr'] == study.rate(i),
                    'Invalid step',
                )
                need(math.isfinite(step['loss']) and math.isfinite(step['norm']), 'Nonfinite step')
                need((step['tokens'], step['targets']) == (tokens, targets), 'Step exposure mismatch')
        need(
            i == stats['updates'] == study.RECIPE['updates']
            and tokens == stats['tokens']
            and targets == stats['targets'],
            'Fit exposure mismatch',
        )
    need(len({costs[name]['tokens'] for name in study.ARMS}) == 1, 'Mismatched inputs')
    result = study.score(run, plan, digest)
    need(result == read(run / 'results.json'), 'Score drift')
    return dict(
        **info,
        **result,
        coverage=plan['coverage'],
        costs=costs,
        locked=sha(run / 'locked.json'),
        updates=timing['observed_training_steps'],
        responses=len(prompts) * len(costs),
    )


if __name__ == '__main__':
    print(json.dumps(report(), allow_nan=False, indent=2, sort_keys=True))
