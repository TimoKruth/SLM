"""Private CPU reconstruction of both schedules, cumulative states and fresh ranking draw."""

import json
import math
from collections import Counter

from benchmark_eval.storage import sha
from fastcycle import study_rival as study
from fastcycle.tandem_worker import Stream
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.hundred_report import campaign
from tools.screen_report import read, timestamp
from tools.tandem_report import diagnostics, endpoints

COUNTERS = ('updates', 'targets', 'source_tokens', 'by_task')


def replay_prefix(rows, streams, initial, limit, observe=None):
    """Check each dispatch against the original budget, including an interrupted prefix."""
    times = dict.fromkeys(streams, 0.0)
    states = {}
    for name, stream in streams.items():
        parent = initial.get(name, {})
        if parent:
            stream.rng.bit_generator.state = parent['sampler_state']
            stream.order.bit_generator.state = parent['order_state']
        states[name] = dict(
            step=parent.get('step', 0),
            tokens=parent.get('tokens', 0),
            seconds=0.0,
            **{k: Counter(parent.get(k, {})) for k in COUNTERS},
        )
    for row in rows:
        name = study.prior.next_track(times, limit)
        need(name and row['track'] == name, 'Incorrect time allocation')
        state = states[name]
        need(row['lr'] == study.prior.rate(name, state['step'], state['tokens']), 'LR schedule reset')
        task, _, sources, targets = streams[name].batch(name, state['step'])
        need((row['task'], row['targets']) == (task, targets), 'Incorrect batch')
        need(
            all(math.isfinite(row[k]) and row[k] >= 0 for k in ('loss', 'norm', 'elapsed'))
            and row['elapsed'] > 0,
            'Invalid training metric',
        )
        times[name] += row['elapsed']
        state['seconds'] = times[name]
        state['step'] += 1
        state['tokens'] += sum(sources.values())
        state['updates'][task] += 1
        state['targets'][task] += targets
        state['source_tokens'].update(sources)
        state['by_task'][task] += sum(sources.values())
        need(all(state[k] == row[k] for k in ('step', 'tokens', 'seconds')), 'Cumulative exposure drift')
        if observe is not None:
            observe(row, state, streams[name])
    return states


def replay(rows, streams, initial, limit):
    states = replay_prefix(rows, streams, initial, limit)
    need(min(s['seconds'] for s in states.values()) >= limit, 'Incomplete time allocation')
    return states


def incremental(states, initial):
    result = {}
    for name, state in states.items():
        old = initial.get(name, {})
        row = dict(seconds=state['seconds'])
        for k in ('step', 'tokens'):
            row[k] = state[k] - old.get(k, 0)
        for k in COUNTERS:
            counts = Counter(state[k])
            counts.subtract(old.get(k, {}))
            need(min(counts.values()) >= 0, 'Regressed count')
            row[k] = +counts
        result[name] = row
    return result


def gates(scores, losses, previous):
    return {
        '98m': scores['98m']['paired']['interval_pp'][0] > 0
        and losses['98m-end'] <= 1.02 * losses['98m-start'],
        '351m': abs(previous - losses['351m-start']) <= 1e-5
        and losses['351m-end'] <= 0.98 * losses['351m-start'],
    }


def report():
    run = study.RUN
    plan, timing, info = campaign(study)
    receipt = read(study.REPORT / 'preparation.json')
    auth = read(run / 'authorization.json')
    lock = read(run / 'locked.json')
    result = read(run / 'results.json')
    digest = info['plan_sha256']
    need(
        receipt['coverage'] == plan['coverage'] == read(run / 'coverage.json')
        and receipt['recipe'] == plan['recipe']
        and receipt['inputs'] == len(plan['inputs'])
        and receipt['diagnostic_sha256'] == sha(run / 'diagnostic.json')
        and receipt['retire_sha256'] == sha(run / 'retire.json'),
        'Invalid receipt',
    )
    need(
        auth['budget_seconds'] == study.RECIPE['seconds']
        and auth['start'] < lock['at'] <= read(run / 'status.json')['heartbeat']
        and lock['plan'] == digest
        and sha(run / 'steps.jsonl') == lock['ledger'],
        'Invalid seal',
    )
    tok = load_tokenizer(study.parent())
    panel, diagnostic = study.draw(run, tok)
    need(
        diagnostic == read(run / 'diagnostic.json')
        and [[g, p] for _, g, p, _ in panel] == read(run / 'retire.json')
        and [p for _, _, p, _ in panel] == read(run / 'requests.json')
        and [[s, y] for s, _, _, y in panel] == read(run / 'labels.json'),
        'Selection drift',
    )
    initial = {'351m': study.validate_parent()}
    buckets = study.data.pool(read(run / 'training.json'), tok)
    streams = {k: Stream(run, buckets) for k in study.prior.TRACKS}
    rows = [json.loads(line) for line in (run / 'steps.jsonl').read_bytes().splitlines()]
    need(len(rows) == timing['observed_training_steps'] == result['steps'], 'Monitor count differs')
    states = replay(rows, streams, initial, study.RECIPE['active_seconds'])
    stage = incremental(states, initial)
    summary = {
        k: dict(step=s['step'], saved=s['step'], tokens=s['tokens'], seconds=s['seconds'])
        for k, s in stage.items()
    }
    need(
        result['tracks'] == summary
        and result['tokens'] == sum(t['tokens'] for t in stage.values())
        and sum(t['seconds'] for t in stage.values()) <= info['seconds'],
        'Incorrect stage exposure',
    )
    validated = endpoints(run, lock, states, streams, digest, rows)
    for name, t in stage.items():
        v = validated[name]
        t.update(
            checkpoint=v['checkpoint'],
            hashes=v['hashes'],
            share_percent=v['share_percent'],
            cumulative_step=v['step'],
            cumulative_tokens=v['tokens'],
            active_tokens_per_second=round(t['tokens'] / t['seconds'], 2),
        )
    losses, details = diagnostics(run, lock)
    previous = read(study.RECEIPT)
    for name, phase in [('98m', 'start'), ('351m', 'end')]:
        need(
            abs(losses[name + '-start'] - previous['losses'][name + '-' + phase]) <= 1e-5,
            'Wrong initial model',
        )
    scores = study.prior.score(run, digest)
    need(result['scores'] == scores and result['losses'] == losses, 'Changed scores')
    return dict(
        **info,
        deadline=timestamp(auth['deadline']),
        tracks=stage,
        scores=scores,
        losses=losses,
        diagnostics=details,
        advance=gates(scores, losses, previous['losses']['351m-end']),
        option_counts=Counter(str(len(study.data.parse_options(p).texts)) for _, _, p, _ in panel),
        steps=len(rows),
        tokens=result['tokens'],
        peak_mib=result['peak_mib'],
        ledger=lock['ledger'],
        locked=sha(run / 'locked.json'),
    )


if __name__ == '__main__':
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
