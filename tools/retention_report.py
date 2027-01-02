"""Verify the selection, full and empty controls, sampling and chronology without inference."""

import json
from collections import Counter

from benchmark_eval.storage import sha
from fastcycle import study_retention as study
from fastcycle.tandem_worker import Stream as Natural
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.hundred_report import campaign
from tools.rival_report import gates, incremental, replay
from tools.screen_report import read, timestamp
from tools.tandem_report import diagnostics, endpoints


def reconstruct(run, receipt, plan):
    return reconstruct_streams(
        study, lambda name, run, buckets, tok: Natural(run, buckets), run, receipt, plan
    )


def reconstruct_streams(study, stream, run, receipt, plan):
    need(
        receipt['coverage'] == plan['coverage'] == read(run / 'coverage.json')
        and receipt['recipe'] == plan['recipe']
        and receipt['inputs'] == len(plan['inputs'])
        and receipt['retire_sha256'] == sha(run / 'retire.json'),
        'Invalid receipt',
    )
    tok = load_tokenizer(study.parent())
    initial = {'351m': study.validate_parent()}
    buckets = study.data.pool(read(run / 'training.json'), tok)
    streams = {name: stream(name, run, buckets, tok) for name in study.prior.TRACKS}
    rows = [json.loads(line) for line in (run / 'steps.jsonl').read_bytes().splitlines()]
    return tok, initial, streams, rows


def report():
    run = study.RUN
    if read(run / 'status.json')['status'] == 'stopped':
        from tools.retention_stop import interrupted

        return interrupted(reconstruct)
    plan, timing, info = campaign(study)
    receipt = read(study.REPORT / 'preparation.json')
    auth = read(run / 'authorization.json')
    lock = read(run / 'locked.json')
    result = read(run / 'results.json')
    digest = info['plan_sha256']
    need(
        auth['budget_seconds'] == study.RECIPE['seconds']
        and auth['start'] < lock['at'] <= read(run / 'status.json')['heartbeat']
        and lock['plan'] == digest
        and sha(run / 'steps.jsonl') == lock['ledger'],
        'Invalid seal',
    )
    tok, initial, streams, rows = reconstruct(run, receipt, plan)
    panel, capacity = study.draw(run, tok)
    need(
        capacity == plan['coverage']['capacity']
        and [[g, p] for _, g, p, _ in panel] == read(run / 'retire.json')
        and [p for _, _, p, _ in panel] == read(run / 'requests.json')
        and [[s, y] for s, _, _, y in panel] == read(run / 'labels.json'),
        'Selection drift',
    )
    need(len(rows) == timing['observed_training_steps'] == result['steps'], 'Monitor count differs')
    states = replay(rows, streams, initial, study.RECIPE['active_seconds'])
    stage = incremental(states, initial)
    teacher = read(run / 'teacher.json')
    need(
        teacher == dict(weights=study.prior.gap.BASE, plan=digest, updates=stage['98m']['updates']['choice']),
        'Teacher drift',
    )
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
    scores = study.score(run, digest)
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
        horizons={
            name: {str(t): read(run / name / f'blind-{t}.json') for t in study.RECIPE['horizons']}
            for name in study.prior.TRACKS
        },
        teacher=teacher,
        steps=len(rows),
        tokens=result['tokens'],
        peak_mib=result['peak_mib'],
        ledger=lock['ledger'],
        locked=sha(run / 'locked.json'),
    )


if __name__ == '__main__':
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
