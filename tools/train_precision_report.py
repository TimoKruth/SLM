"""Reconstruct every batch hash, synchronized allocation, prediction and paired speed ratio."""

import json
import math
from collections import defaultdict

from benchmark_eval.storage import sha
from fastcycle import study_precision as study
from fastcycle.tandem_worker import Stream
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.hundred_report import campaign
from tools.screen_report import read, timestamp


def report():
    run = study.RUN
    plan, timing, info = campaign(study)
    receipt = read(study.REPORT / 'preparation.json')
    lock = read(run / 'locked.json')
    result = read(run / 'results.json')
    auth = read(run / 'authorization.json')
    need(
        lock['plan'] == info['plan_sha256']
        and lock['ledger'] == sha(run / 'steps.jsonl')
        and auth['start'] < lock['at'] <= read(run / 'status.json')['heartbeat']
        and auth['budget_seconds'] == study.RECIPE['seconds']
        and receipt['inputs'] == len(plan['inputs'])
        and receipt['recipe'] == plan['recipe']
        and receipt['coverage'] == plan['coverage'] == read(run / 'coverage.json')
        and receipt['retire_sha256'] == sha(run / 'retire.json'),
        'Seal drift',
    )
    tok = load_tokenizer(study.parent())
    panel, table = study.draw(run, tok, study.retired_passage, study.RECIPE['panel_seed'])
    need(
        table == plan['coverage']['capacity']
        and [[g, p] for _, g, p, _ in panel] == read(run / 'retire.json')
        and [p for _, _, p, _ in panel] == read(run / 'requests.json')
        and [[s, y] for s, _, _, y in panel] == read(run / 'labels.json'),
        'Draw drift',
    )
    parent = study.validate_parent()
    buckets = study.data.pool(read(run / 'training.json'), tok)
    streams = {k: Stream(run, buckets) for k in study.ARMS}
    times = dict.fromkeys(study.ARMS, 0.0)
    steps = dict.fromkeys(study.ARMS, 0)
    tokens = dict.fromkeys(study.ARMS, 0)
    for k, s in streams.items():
        if k[0] == '351m':
            steps[k], tokens[k] = parent['step'], parent['tokens']
            s.rng.bit_generator.state = parent['sampler_state']
            s.order.bit_generator.state = parent['order_state']
    matched = defaultdict(list)
    rows = [json.loads(line) for line in (run / 'steps.jsonl').read_bytes().splitlines()]
    for row in rows:
        k = row['track'], row['mode']
        need(k == study.pick(times, study.RECIPE['active_seconds']), 'Allocation drift')
        need(row['lr'] == study.prior.rate(k[0], steps[k], tokens[k]), 'Schedule drift')
        task, batch, counts, targets = streams[k].batch(k[0], steps[k])
        need(
            row['task'] == task
            and row['targets'] == targets
            and row['batch_hash'] == study.fingerprint(batch)
            and row['new_tokens'] == sum(counts.values()),
            'Changed inputs',
        )
        need(
            all(math.isfinite(row[x]) and row[x] >= 0 for x in ('elapsed', 'norm', 'loss'))
            and row['elapsed'] > 0,
            'Invalid metric',
        )
        tokens[k] += row['new_tokens']
        times[k] += row['elapsed']
        steps[k] += 1
        need(
            row['step'] == steps[k] and row['seconds'] == times[k] and row['tokens'] == tokens[k],
            'Exposure drift',
        )
        matched[k].append(row)
    need(
        min(times.values()) >= 60
        and sum(times.values()) <= info['seconds']
        and len(rows) == timing['observed_training_steps'] == result['steps']
        and sum(r['new_tokens'] for r in rows) == result['tokens'],
        'Incomplete stage',
    )
    arms = {}
    for k, s in streams.items():
        key = '-'.join(k)
        need(
            lock['states'][key]
            == dict(
                step=steps[k],
                tokens=tokens[k],
                sampler=s.rng.bit_generator.state,
                order=s.order.bit_generator.state,
            ),
            'RNG drift',
        )
        arms[key] = dict(
            seconds=times[k],
            steps=len(matched[k]),
            tokens=sum(r['new_tokens'] for r in matched[k]),
            journal=lock['journals'][key],
        )
    scores = study.grade(run, lock)
    need(scores == result['scores'], 'Changed scores')
    speeds = {n: study.speed(matched[n, 'fp32'], matched[n, 'bf16']) for n in study.prior.TRACKS}
    proceed = all(
        speeds[n]['ratio'] >= 1.1 and scores[n]['paired']['candidate'] >= scores[n]['paired']['baseline'] - 2
        for n in speeds
    )
    return dict(
        **info,
        deadline=timestamp(auth['deadline']),
        **result,
        arms=arms,
        speeds=speeds,
        wall_tokens_per_second=result['tokens'] / info['seconds'],
        longer_trial=proceed,
        ledger=lock['ledger'],
        locked=sha(run / 'locked.json'),
    )


if __name__ == '__main__':
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
