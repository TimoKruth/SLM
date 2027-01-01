"""Replay the private time allocation, sampling, endpoint integrity and scoring on CPU."""

import json
import math
from collections import Counter

import numpy as np

from benchmark_eval.storage import sha
from fastcycle import study_tandem as study
from fastcycle import tandem_data
from fastcycle.scratch_data import sampler
from fastcycle.study_joint import parent
from fastcycle.tandem_worker import Stream
from screening.prepare import DATA, need
from slm.artifacts import load_tokenizer
from tools.hundred_report import campaign
from tools.screen_report import check_weights, read, timestamp


def replay(rows, streams, limit):
    ledger = dict.fromkeys(study.TRACKS, 0.0)
    states = {
        name: dict(
            step=0,
            tokens=0,
            seconds=0.0,
            updates=Counter(),
            targets=Counter(),
            by_task=Counter(),
            source_tokens=Counter(),
        )
        for name in ledger
    }
    for row in rows:
        name = study.next_track(ledger, limit)
        need(name is not None and row['track'] == name, 'Out-of-turn update')
        state = states[name]
        need(row['lr'] == study.rate(name, state['step'], state['tokens']), 'Learning rate mismatch')
        task, _, sources, targets = streams[name].batch(name, state['step'])
        need(row['task'] == task and row['targets'] == targets, 'Batch mismatch')
        need(
            all(math.isfinite(row[k]) and row[k] >= 0 for k in ('loss', 'norm', 'elapsed'))
            and row['elapsed'] > 0,
            'Invalid training metric',
        )
        ledger[name] += row['elapsed']
        state['seconds'] = ledger[name]
        state['step'] += 1
        state['tokens'] += sum(sources.values())
        state['source_tokens'].update(sources)
        state['by_task'][task] += sum(sources.values())
        state['targets'][task] += targets
        state['updates'][task] += 1
        need(all(state[k] == row[k] for k in ('step', 'seconds', 'tokens')), 'Step mismatch')
    need(study.next_track(ledger, limit) is None, 'Short allocation')
    return states


def checkpoint(folder, name, state, lr, spec):
    model = folder / 'model.safetensors'
    check_weights(model)
    with model.open('rb') as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
        header.pop('__metadata__', None)
        shapes = {k: tuple(v['shape']) for k, v in header.items()}
        pos = 0
        for k in sorted(header, key=lambda k: header[k]['data_offsets'][0]):
            size = math.prod(shapes[k]) * 4
            need(header[k]['data_offsets'] == [pos, pos + size], 'Invalid tensor layout')
            pos += size
        need(pos == spec['parameters'] * 4 == model.stat().st_size - f.tell(), 'Wrong checkpoint size')
    with np.load(folder / 'optimizer.npz', allow_pickle=False) as opt:
        moments = {k + '.' + suffix: v for k, v in shapes.items() for suffix in ('m', 'v')}
        need(
            set(opt.files) == {'step', 'learning_rate', *moments} and len(opt.files) == len(moments) + 2,
            'Missing optimizer state',
        )
        need(
            opt['step'].item() == state['step'] and opt['learning_rate'].item() == float(np.float32(lr)),
            'Optimizer counter mismatch',
        )
        for k, shape in moments.items():
            value = opt[k]
            need(
                value.dtype == np.float32 and value.shape == shape and np.isfinite(value).all(),
                'Invalid moment',
            )
            if k.endswith('.v'):
                need((value >= 0).all(), 'Negative second moment')
    need(
        state['track'] == name and sum(state['source_tokens'].values()) == state['tokens'],
        'Wrong training state',
    )


def endpoints(run, lock, states, streams, digest, rows):
    totals = {}
    for name, state in states.items():
        folder = run / name
        step = state['step']
        tail = f'checkpoint-{step:07d}'
        need(read(folder / 'latest.json') == {'checkpoint': tail}, 'Wrong endpoint')
        need(sha(folder / 'tokenizer.json') == sha(DATA / 'tokenizer.json'), 'Different tokenizer')
        folder = folder / tail
        files = ('model.safetensors', 'model_config.json', 'optimizer.npz', 'state.json')
        need(lock['checkpoints'][name] == {k: sha(folder / k) for k in files}, 'Changed endpoint')
        expected = dict(
            state,
            signature=digest,
            track=name,
            sampler_state=streams[name].rng.bit_generator.state,
            order_state=streams[name].order.bit_generator.state,
        )
        need(read(folder / 'state.json') == expected, 'Training state mismatch')
        spec = study.TRACKS[name]
        config = {k: spec[k] for k in ('dim', 'heads', 'hidden', 'layers')}
        need(
            read(folder / 'model_config.json') == dict(config, vocab_size=16384, context=1024),
            'Wrong model config',
        )
        lr = next(row['lr'] for row in reversed(rows) if row['track'] == name)
        checkpoint(folder, name, expected, lr, spec)
        totals[name] = dict(
            **state,
            active_tokens_per_second=round(state['tokens'] / state['seconds'], 2),
            share_percent=round(100 * state['seconds'] / sum(x['seconds'] for x in states.values()), 4),
            checkpoint=tail,
            hashes=lock['checkpoints'][name],
        )
    return totals


def diagnostics(run, lock):
    dev = sampler(run, 'dev', 991)
    counts = {s: sum(int(dev.batch(2, s)[3].sum()) for _ in range(2)) for s in dev.names}
    losses = {}
    details = {}
    for name in study.TRACKS:
        for phase in ('start', 'end'):
            key = name + '-' + phase
            path = run / (key + '-loss.json')
            need(sha(path) == lock['losses'][key], 'Changed diagnostic')
            diagnostic = read(path)
            table = diagnostic['sources']
            details[key] = table
            need({s: d['answer_tokens'] for s, d in table.items()} == counts, 'Different loss batches')
            values = [table[s]['answer_loss'] for s in dev.names]
            need(all(math.isfinite(v) and v >= 0 for v in values), 'Invalid loss')
            losses[key] = float(np.mean(values))
            need(diagnostic['macro_answer_loss'] == losses[key], 'Wrong macro loss')
    return losses, details


def gates(scores, losses):
    bounds = scores['98m']['paired']['interval_pp']
    return {
        '98m': bounds[0] > 0 and losses['98m-end'] <= 1.02 * losses['98m-start'],
        '351m': losses['351m-end'] < losses['351m-start'],
    }


def report():
    run = study.RUN
    plan, timing, info = campaign(study)
    receipt = read(study.REPORT / 'preparation.json')
    auth = read(run / 'authorization.json')
    digest = info['plan_sha256']
    need(
        receipt['recipe'] == plan['recipe']
        and receipt['inputs'] == len(plan['inputs'])
        and receipt['coverage'] == plan['coverage']
        and receipt['retire_sha256'] == sha(run / 'retire.json')
        and auth['budget_seconds'] == study.RECIPE['seconds'],
        'Invalid receipt',
    )
    lock = read(run / 'locked.json')
    need(
        auth['start'] < lock['at'] <= read(run / 'status.json')['heartbeat'] and lock['plan'] == digest,
        'Invalid seal',
    )
    need(sha(run / 'steps.jsonl') == lock['ledger'], 'Changed ledger')
    rows = [json.loads(line) for line in (run / 'steps.jsonl').read_bytes().splitlines()]
    result = read(run / 'results.json')
    need(len(rows) == timing['observed_training_steps'] == result['steps'], 'Monitor count differs')
    buckets = tandem_data.pool(read(run / 'training.json'), load_tokenizer(parent()))
    streams = {k: Stream(run, buckets) for k in study.TRACKS}
    states = replay(rows, streams, study.RECIPE['active_seconds'])
    summary = {
        name: dict(step=s['step'], tokens=s['tokens'], seconds=s['seconds'], saved=s['step'])
        for name, s in states.items()
    }
    need(
        summary == result['tracks'] and sum(x['tokens'] for x in states.values()) == result['tokens'],
        'Wrong totals',
    )
    need(sum(x['seconds'] for x in states.values()) <= info['seconds'], 'Impossible ledger')
    tracks = endpoints(run, lock, states, streams, digest, rows)
    losses, details = diagnostics(run, lock)
    scores = study.score(run, digest)
    need(scores == result['scores'] and losses == result['losses'], 'Score drift')
    return dict(
        **info,
        deadline=timestamp(auth['deadline']),
        tracks=tracks,
        scores=scores,
        losses=losses,
        diagnostics=details,
        option_counts=Counter(str(len(study.parse_options(p).texts)) for p in read(run / 'requests.json')),
        advance=gates(scores, losses),
        steps=len(rows),
        tokens=result['tokens'],
        peak_mib=result['peak_mib'],
        ledger=lock['ledger'],
        locked=sha(run / 'locked.json'),
    )


if __name__ == '__main__':
    print(json.dumps(report(), allow_nan=False, indent=2, sort_keys=True))
