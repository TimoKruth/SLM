"""Audit round one without importing MLX, loading an inference model or changing a run."""

import json
import math
from collections import Counter
from statistics import mean

import numpy as np

from benchmark_eval.storage import sha
from fastcycle import study_scratch as study
from fastcycle.power_budget import action
from fastcycle.run import monitor, verify
from fastcycle.scratch_data import sampler
from fastcycle.study_scratch import END, PHASE, RECIPE, RESERVE, RUN
from screening.prepare import DATA, need
from slm.artifacts import resolve_model, validate_weights
from slm.breadth import BENCHMARK47_FAMILIES
from tools.screen_report import check_weights, read, resources, timestamp


def journal(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def development(rows):
    expected = sampler(RUN, 'dev', RECIPE['eval_seed'])
    counts = {
        name: sum(
            int(expected.batch(RECIPE['batch_size'], name)[3].sum()) for _ in range(RECIPE['eval_batches'])
        )
        for name in expected.names
    }
    curve = []
    for row in rows:
        sources = row['sources']
        need({k: v['answer_tokens'] for k, v in sources.items()} == counts, 'Changed development batch size')
        macro = mean(v['answer_loss'] for v in sources.values())
        need(
            math.isfinite(macro) and abs(macro - row['macro_answer_loss']) < 1e-10,
            'Invalid development average',
        )
        curve.append(dict(at=timestamp(row['at']), step=row['step'], tokens=row['tokens'], loss=macro))
    need(
        curve[0]['step'] == 0
        and len(curve) > 1
        and all(a['step'] < b['step'] for a, b in zip(curve, curve[1:])),
        'Invalid curve',
    )
    return dict(
        curve=curve,
        delta=curve[-1]['loss'] - curve[0]['loss'],
        sources=len(counts),
        answer_tokens=sum(counts.values()),
        initial=rows[0]['sources'],
        last=rows[-1]['sources'],
    )


def checkpoint(result):
    model = resolve_model(RUN)
    folder = model.weights.parent
    state = read(folder / 'state.json')
    config = read(RUN / 'model/config.json')
    need(
        model.config == RECIPE['model'] and validate_weights(model) == RECIPE['parameters'], 'Model mismatch'
    )
    need(
        config['initialization'] == 'random' and sha(model.tokenizer) == sha(DATA / 'tokenizer.json'),
        'Initialization drift',
    )
    need(folder.name == result['checkpoint'] == f'checkpoint-{state["step"]:07d}', 'Wrong endpoint')
    need(all(result[k] == v for k, v in state.items() if k != 'sampler_state'), 'Final state mismatch')
    check_weights(model.weights)
    with model.weights.open('rb') as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
    header.pop('__metadata__', None)
    optimizer = folder / 'optimizer.npz'
    with np.load(optimizer, allow_pickle=False) as opt:
        names = {k + '.' + part for k in header for part in ('m', 'v')}
        need(
            set(opt.files) == names | {'step', 'learning_rate'} and opt['step'].item() == state['step'],
            'Adam state mismatch',
        )
        rate = opt['learning_rate'].item()
        for k in names:
            array = opt[k]
            need(list(array.shape) == header[k[:-2]]['shape'] and np.isfinite(array).all(), 'Invalid moment')
    # Replay only CPU sampling, comparing the RNG and source counters at the endpoint.
    train = sampler(RUN, 'train', RECIPE['seed'])
    totals = Counter()
    for _ in range(state['step']):
        train.batch(RECIPE['batch_size'])
        totals.update(train.last_batch_source_tokens)
    before_last = state['tokens'] - sum(train.last_batch_source_tokens.values())
    need(math.isclose(rate, study.rate(state['step'] - 1, before_last), rel_tol=1e-6), 'Learning rate drift')
    need(train.rng.bit_generator.state == state['sampler_state'], 'Sampler mismatch')
    need(totals == state['source_tokens'] and sum(totals.values()) == state['tokens'], 'Token mismatch')
    families = {
        family: sum(totals[name] for name in sources) for family, sources in BENCHMARK47_FAMILIES.items()
    }
    need(sum(families.values()) == state['tokens'], 'Family inventory mismatch')
    return dict(
        name=folder.name,
        weights_sha256=sha(model.weights),
        optimizer_sha256=sha(optimizer),
        state_sha256=sha(folder / 'state.json'),
        parameters=RECIPE['parameters'],
        tokens_by_source=dict(totals),
        tokens_by_family=families,
        sampler_replayed=True,
        last_learning_rate=rate,
    )


def audit():
    digest = read(study.PROTOCOL.with_name('preparation.json'))['plan_sha256']
    verify(study, RUN, digest)
    auth = read(RUN / 'authorization.json')
    status = read(RUN / 'status.json')
    result = read(RUN / 'results.json')
    need(
        status['status'] == 'completed' and status['result'] == result and not (RUN / 'STOP').exists(),
        'Incomplete round',
    )
    need(
        auth['plan_sha256'] == digest == result['signature']
        and auth['explicit_start']
        and not auth['automatic_retry'],
        'Authorization mismatch',
    )
    start, end = auth['start'], status['heartbeat']
    need(
        auth['queued']
        <= start
        <= result['started_at']
        < result['finished']
        <= end
        <= auth['deadline']
        == END,
        'Invalid window',
    )
    timings = monitor(RUN, PHASE, study.worker(PHASE))
    need(timings['observed_training_steps'] == result['step'], 'Monitoring step mismatch')
    rows = journal(RUN / 'model/metrics.jsonl')
    need(
        rows[0]['event'] == 'start' and rows[0]['step'] == 0 and not rows[0]['resumed'],
        'Wrong initialization',
    )
    need(
        rows[-1]['event'] == 'finished'
        and rows[-1]['reason'] == 'cutoff'
        and rows[-1]['step'] == result['step'],
        'Wrong finish',
    )
    need(all(start <= r['at'] <= end for r in rows), 'Out-of-window event')
    power = journal(RUN / 'battery.jsonl')
    rest = False
    for i, r in enumerate(power):
        need(
            start <= r['at'] <= result['finished'] and -5 <= r['at'] - r['ts'] <= 46, 'Telemetry timing drift'
        )
        need(action(r, starting=i == 0, resting=rest) == r['state'] != 'stop', 'Power action drift')
        rest = r['state'] == 'rest'
    levels = [r['percent'] for r in power]
    waiting = journal(RUN / 'waiting.jsonl')
    need(all(r['at'] < start and r['blockers'] for r in waiting), 'Invalid queue history')
    power_times = [start, *(r['at'] for r in power), result['finished']]
    gap = max(b - a for a, b in zip(power_times, power_times[1:]))
    need(gap < 45, 'Incomplete power guard history')
    return dict(
        plan_sha256=digest,
        queued=timestamp(auth['queued']),
        started=timestamp(start),
        finished=timestamp(end),
        deadline=timestamp(END),
        reserve_seconds=RESERVE,
        seconds=round(end - start, 3),
        steps=result['step'],
        tokens=result['tokens'],
        average_tokens_per_second=round(result['tokens'] / (end - start), 2),
        checkpoints=sum(r['event'] == 'checkpoint' for r in rows),
        checkpoint=checkpoint(result),
        development=development([r for r in rows if r['event'] == 'development']),
        resources=resources(start, end),
        battery=dict(
            queue_minimum=min(r['battery']['percent'] for r in waiting if r['battery']),
            maximum_check_gap_seconds=round(gap, 3),
            start=levels[0],
            minimum=min(levels),
            maximum=max(levels),
            end=levels[-1],
            actions=Counter(r['state'] for r in power),
            journal_sha256=sha(RUN / 'battery.jsonl'),
        ),
        peak_sampled_mlx_bytes=max(r.get('peak_bytes', 0) for r in rows),
    )


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2, sort_keys=True, allow_nan=False))
