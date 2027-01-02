"""Audit the interrupted prefix without loading scores or making an endpoint decision."""

from collections import Counter

from benchmark_eval.storage import sha
from fastcycle import study_retention as study
from fastcycle.horizons import first_crossings
from fastcycle.power_budget import action
from fastcycle.run import verify
from screening.prepare import DATA, need
from tools.rival_report import incremental, replay_prefix
from tools.scratch_report import journal
from tools.screen_report import read, resources, timestamp
from tools.tandem_report import checkpoint


def saved_state(folder, row, state, stream, digest):
    name = row['track']
    spec = study.prior.TRACKS[name]
    expected = dict(
        state,
        track=name,
        signature=digest,
        sampler_state=stream.rng.bit_generator.state,
        order_state=stream.order.bit_generator.state,
    )
    cfg = {k: spec[k] for k in ('dim', 'heads', 'hidden', 'layers')}
    need(read(folder / 'state.json') == expected, 'Saved state drift')
    need(read(folder / 'model_config.json') == dict(cfg, vocab_size=16384, context=1024), 'Wrong config')
    checkpoint(folder, name, expected, row['lr'], spec)
    files = ('model.safetensors', 'optimizer.npz', 'state.json', 'model_config.json')
    return dict(
        step=row['step'],
        tokens=row['tokens'],
        seconds=row['seconds'],
        hashes={p: sha(folder / p) for p in files},
    )


def interrupted(reconstruct):
    return audit_prefix(
        study, reconstruct, reason='Fresh AC PowerWatch sample required', saves=2, probe600=True
    )


def audit_prefix(study, reconstruct, *, reason, saves, probe600):
    run = study.RUN
    receipt = read(study.REPORT / 'preparation.json')
    digest = receipt['plan_sha256']
    plan = verify(study, run, digest)
    auth, status = read(run / 'authorization.json'), read(run / 'status.json')
    start, end = auth['start'], status['heartbeat']
    need(
        auth['plan_sha256'] == digest
        and auth['explicit_start']
        and not auth['automatic_retry']
        and auth['budget_seconds'] == study.RECIPE['seconds']
        and start < end < auth['deadline'] == status['deadline'] == start + auth['budget_seconds'],
        'Grant drift',
    )
    need(
        status['status'] == 'stopped'
        and status['phase'] == study.PHASE
        and status['completed'] == []
        and status['error'] == reason
        and (run / 'STOP').read_text().strip() == 'Closed attempt. No retries.'
        and not any((run / p).exists() for p in ('results.json', 'locked.json', 'teacher.json')),
        'Not a closed interruption',
    )
    # STOP closes preparation. Check the original frozen panel without redrawing or grading it.
    retired = read(run / 'retire.json')
    need(
        len({g for g, _ in retired}) == len(retired) == plan['coverage']['items']
        and [p for _, p in retired] == read(run / 'requests.json'),
        'Panel drift',
    )
    _, initial, streams, rows = reconstruct(run, receipt, plan)
    timing = read(run / 'performance' / study.PHASE / 'timings.json')
    last = timing['last_event']
    need(
        timing['mode'] == 'light'
        and timing['status'] == 'running'
        and not timing['errors']
        and timing['metadata']['module'] == study.worker(study.PHASE)
        and timing['metadata']['arguments'] == ['--run', str(run), '--phase', study.PHASE]
        and 0 < last['step'] <= timing['observed_training_steps'] <= len(rows)
        and all(rows[last['step'] - 1][k] == last[k] for k in ('lr', 'loss')),
        'Monitor prefix drift',
    )
    power = journal(run / 'battery.jsonl')
    rest = False
    for i, sample in enumerate(power):
        need(
            start <= sample['at'] <= end
            and -5 <= sample['at'] - sample['ts'] <= 46
            and action(sample, starting=i == 0, resting=rest) == sample['state'] != 'stop',
            'Battery action drift',
        )
        rest = sample['state'] == 'rest'
    levels = [x['percent'] for x in power]
    first = first_crossings(rows, [600]) if probe600 else {}
    saved = {k: [] for k in streams}

    def observe(row, state, stream):
        name = row['track']
        folder = run / name / f'checkpoint-{row["step"]:07d}'
        if folder.is_dir():
            saved[name].append(saved_state(folder, row, state, stream, digest))

    states = replay_prefix(rows, streams, initial, study.RECIPE['active_seconds'], observe)
    tracks = incremental(states, initial)
    total = sum(t['seconds'] for t in tracks.values())
    need(total <= end - start, 'Excess time')
    prior = read(study.RECEIPT)
    for name, t in tracks.items():
        folder = run / name
        expected = [f'checkpoint-{x["step"]:07d}' for x in saved[name]]
        need(
            len(expected) == saves
            and sorted(x.name for x in folder.glob('checkpoint-*')) == expected
            and read(folder / 'latest.json') == {'checkpoint': expected[-1]}
            and sha(folder / 'tokenizer.json') == sha(DATA / 'tokenizer.json'),
            'Checkpoint inventory drift',
        )
        if probe600:
            probe = read(folder / 'blind-600.json')
            need(
                600 <= t['seconds'] < 1200
                and probe['plan'] == digest
                and start < probe['at'] <= end
                and all(probe[k] == first[name, 600][k] for k in ('seconds', 'step'))
                and probe['sha256'] == sha(folder / 'blind-600.npy')
                and sorted(p.name for p in folder.glob('blind-*')) == ['blind-600.json', 'blind-600.npy'],
                'Blind journal drift',
            )
            t['blind'] = probe
        else:
            need(
                not any(folder.glob('blind-*'))
                and t['seconds'] < study.RECIPE['save_seconds']
                and saved[name][0]['step'] == initial.get(name, {}).get('step', 0) + 10,
                'Unexpected early save or probe',
            )
        key = '98m-start' if name == '98m' else '351m-end'
        need(
            abs(read(run / f'{name}-start-loss.json')['macro_answer_loss'] - prior['losses'][key]) <= 1e-5,
            'Parent mismatch',
        )
        t.update(
            cumulative_step=states[name]['step'],
            cumulative_tokens=states[name]['tokens'],
            share_percent=round(100 * t['seconds'] / total, 4),
            saved=saved[name],
        )
    return dict(
        status='interrupted',
        reason=status['error'],
        plan_sha256=digest,
        started=timestamp(start),
        finished=timestamp(end),
        deadline=timestamp(auth['deadline']),
        seconds=round(end - start, 3),
        resources=resources(start, end),
        battery=dict(
            start=levels[0],
            minimum=min(levels),
            last=levels[-1],
            actions=Counter(r['state'] for r in power),
            last_sample_age_seconds=round(end - power[-1]['ts'], 3),
        ),
        monitor_steps=timing['observed_training_steps'],
        monitor_last_event=last['step'],
        steps=len(rows),
        tokens=sum(t['tokens'] for t in tracks.values()),
        tracks=tracks,
        ledger=sha(run / 'steps.jsonl'),
        retired=plan['coverage']['items'],
        graded=0,
    )
