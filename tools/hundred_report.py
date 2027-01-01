"""Reproduce the two private 100M receipts without running either model."""

import argparse
import json
import math
from collections import Counter
from statistics import mean

import numpy as np

from benchmark_eval.storage import sha
from fastcycle import study_hundred as train
from fastcycle import study_matched as benchmark
from fastcycle.power_budget import action
from fastcycle.run import monitor, verify
from screening.prepare import need
from slm.artifacts import load_tokenizer, resolve_model, validate_weights
from slm.breadth import BENCHMARK47_FAMILIES
from tools.scratch_report import journal
from tools.screen_report import check_weights, read, resources, timestamp


def campaign(study):
    run = study.RUN
    receipt = read(study.REPORT / 'preparation.json')
    auth = read(run / 'authorization.json')
    state = read(run / 'status.json')
    digest = receipt['plan_sha256']
    plan = verify(study, run, digest)
    need(
        auth['plan_sha256'] == digest and auth['explicit_start'] and not auth['automatic_retry'],
        'Unexpected grant',
    )
    need(
        state['status'] == 'completed'
        and state['completed'] == [study.PHASE]
        and not (run / 'STOP').exists(),
        'Incomplete',
    )
    start, end = auth['start'], state['heartbeat']
    need(
        start < end <= state['deadline'] == auth['deadline'] == start + study.RECIPE['seconds'],
        'Window drift',
    )
    timings = monitor(run, study.PHASE, study.worker(study.PHASE))
    power = journal(run / 'battery.jsonl')
    rest = False
    for i, r in enumerate(power):
        need(start <= r['at'] <= end and -5 <= r['at'] - r['ts'] <= 46, 'Stale sample')
        need(action(r, starting=i == 0, resting=rest) == r['state'] != 'stop', 'Power action drift')
        rest = r['state'] == 'rest'
    levels = [r['percent'] for r in power]
    times = [start, *[r['at'] for r in power], end]
    report = dict(
        plan_sha256=digest,
        started=timestamp(start),
        finished=timestamp(end),
        seconds=round(end - start, 3),
        resources=resources(start, end),
        battery=dict(
            start=levels[0],
            minimum=min(levels),
            end=levels[-1],
            actions=Counter(r['state'] for r in power),
            maximum_check_gap_seconds=round(max(b - a for a, b in zip(times, times[1:])), 3),
            journal_sha256=sha(run / 'battery.jsonl'),
        ),
    )
    return plan, timings, report


def training():
    plan, timing, info = campaign(train)
    run = train.RUN
    result = read(run / 'results.json')
    f = resolve_model(run)
    folder = f.weights.parent
    state = read(folder / 'state.json')
    need(
        f.config == train.RECIPE['model'] and validate_weights(f) == train.RECIPE['parameters'],
        'Model mismatch',
    )
    need(
        folder.name == result['checkpoint'] and sha(f.tokenizer) == sha(train.PARENT / 'tokenizer.json'),
        'Wrong endpoint',
    )
    need(
        state['signature'] == info['plan_sha256']
        and state['parent_signature'] == read(train.RECEIPT)['plan_sha256'],
        'Wrong lineage',
    )
    need(all(result[k] == v for k, v in state.items() if k != 'sampler_state'), 'Final state mismatch')
    need(state['step'] - train.START_STEP == timing['observed_training_steps'], 'Monitoring mismatch')
    need(all(state[k] == v for k, v in plan['coverage'].items()), 'Sampler mismatch')
    need(train.prepare(run) == plan['coverage'], 'Independent replay failed')
    check_weights(f.weights)
    with f.weights.open('rb') as stream:
        header = json.loads(stream.read(int.from_bytes(stream.read(8), 'little')))
    header.pop('__metadata__', None)
    optimizer = folder / 'optimizer.npz'
    with np.load(optimizer, allow_pickle=False) as opt:
        names = {k + '.' + part for k in header for part in ('m', 'v')}
        need(
            set(opt.files) == names | {'step', 'learning_rate'} and opt['step'].item() == state['step'],
            'Adam mismatch',
        )
        rate = opt['learning_rate'].item()
        for k in names:
            v = opt[k]
            need(list(v.shape) == header[k[:-2]]['shape'] and np.isfinite(v).all(), 'Invalid moment')
    rows = journal(run / 'model/metrics.jsonl')
    first = rows[0]
    need(
        first['resumed'] and first['step'] == train.START_STEP and first['tokens'] == train.START_TOKENS,
        'Wrong start',
    )
    updates = [r for r in rows if r['event'] == 'train']
    need(
        updates[-1]['step'] == state['step'] and math.isclose(rate, updates[-1]['lr'], rel_tol=1e-6),
        'LR mismatch',
    )
    need(
        rows[-1]['reason'] == 'token_target' and train.TARGET <= state['tokens'] < train.TARGET + 2048,
        'Wrong crossing',
    )
    source = state['source_tokens']
    previous = read(train.RECEIPT)['checkpoint']['tokens_by_source']
    added = {k: v - previous.get(k, 0) for k, v in source.items()}
    new_tokens = state['tokens'] - train.START_TOKENS
    need(sum(added.values()) == new_tokens, 'Missing tokens')
    dev = [
        dict(step=r['step'], tokens=r['tokens'], loss=r['macro_answer_loss'])
        for r in rows
        if r['event'] == 'development'
    ]
    return dict(
        **info,
        steps=state['step'],
        tokens=state['tokens'],
        additional_steps=state['step'] - train.START_STEP,
        additional_tokens=new_tokens,
        tokens_per_second=round(new_tokens / info['seconds'], 2),
        checkpoints=sum(r['event'] == 'checkpoint' for r in rows),
        development=dev,
        peak_sampled_mlx_bytes=max(r['peak_bytes'] for r in updates),
        checkpoint=dict(
            name=folder.name,
            weights_sha256=sha(f.weights),
            optimizer_sha256=sha(optimizer),
            state_sha256=sha(folder / 'state.json'),
            parameters=train.RECIPE['parameters'],
            sampler_replayed=True,
            last_learning_rate=rate,
            tokens_by_source=source,
            added_by_source=added,
            added_by_family={k: sum(added[s] for s in names) for k, names in BENCHMARK47_FAMILIES.items()},
        ),
    )


def matched():
    plan, timing, info = campaign(benchmark)
    run = benchmark.RUN
    results = read(run / 'results.json')
    lock = read(run / 'locked.json')
    need(
        sha(run / 'locked.json') == results['locked'] and lock['plan'] == info['plan_sha256'],
        'Journal seal drift',
    )
    need(timing['observed_training_steps'] == 0, 'Unexpected training')
    cov = plan['coverage']
    need(
        read(run / 'authorization.json')['start'] <= lock['at'] < read(run / 'status.json')['heartbeat'],
        'Invalid seal time',
    )
    key = read(run / 'selection.json')
    items, details = benchmark.panel.draw(load_tokenizer(benchmark.models()['98m']), key['seed'])
    need(
        details == cov['draw']
        and key['indices'] == [i for i, _, _ in items]
        and read(run / 'requests.json') == [p for _, _, p in items],
        'Draw replay mismatch',
    )
    for arm in benchmark.ARMS:
        need(journal(run / (arm + '.jsonl')) == read(run / (arm + '.json')), 'Journal drift')
    replay = benchmark.score(run, cov, lambda: None)
    need(all(v == results[k] for k, v in replay.items()), 'Grading replay mismatch')
    previous = read(train.RECEIPT)['development']
    losses = results['losses']
    counts = {k: v['answer_tokens'] for k, v in previous['last'].items()}
    for arm in benchmark.ARMS:
        sources = losses[arm]['sources']
        need({k: v['answer_tokens'] for k, v in sources.items()} == counts, 'Diagnostic batch size mismatch')
        macro = mean(v['answer_loss'] for v in sources.values())
        need(math.isfinite(macro) and abs(macro - losses[arm]['macro_answer_loss']) < 1e-10, 'Invalid loss')
    results['prediction_seconds'] = results.pop('seconds')
    return dict(
        **info,
        **results,
        coverage=cov,
        journals=lock['journals'],
        draw_replayed=True,
        prompt_sha256=sha(run / 'requests.json'),
        prior_development_loss=previous['curve'][-1]['loss'],
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['training', 'matched'])
    stage = parser.parse_args().stage
    print(
        json.dumps(
            training() if stage == 'training' else matched(), indent=2, sort_keys=True, allow_nan=False
        )
    )
