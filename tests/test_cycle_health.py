import json
import os
import sqlite3

import pytest

from tools import cycle_health as health
from tools.install_cycle_health import ROOT

status = health.reader(ROOT / '.agents/skills/read-training-status/scripts/status.py')


@pytest.fixture
def campaign(tmp_path):
    run = tmp_path / 'runs/test'
    run.mkdir(parents=True)
    (run / 'status.json').write_text(
        json.dumps(dict(status='running', phase='F-train', deadline=2000, heartbeat=100))
    )
    (run / 'authorization.json').write_text(json.dumps(dict(parent=os.getpid(), deadline=2000)))
    return run


def test_worker_heartbeat(campaign):
    for phase, heartbeat in [('F-train', None), ('F-train', 50), ('E-train', 990), ('F-train', 990)]:
        row = dict(phase=phase, step=25)
        if heartbeat:
            row['heartbeat'] = heartbeat
        (campaign / 'progress.json').write_text(json.dumps(row))
        state = status.summarize(campaign, 1000, [])
        assert state['supervisor_process']['present']
        assert state['budget_seconds_remaining_now'] == 1000
        if phase == 'F-train' and heartbeat == 990:
            assert state['progress']['step'] == 25
            assert not state['warnings']
        else:
            assert 'stale_or_missing_liveness_timestamp' in state['warnings']
    assert status.timestamp('1970-01-01T00:01:40Z') == 100
    assert status.timestamp(True) is None
    assert status.timestamp(float('nan')) is None


def test_sample_trace_and_slowdown(campaign, tmp_path):
    db = tmp_path / 'missing'
    previous = {}
    for i, elapsed in enumerate([20, 70, 120, 170, 270], 1):
        row = dict(
            phase='F-train',
            heartbeat=900 + elapsed,
            step=i * 100,
            tokens=i * 400,
            targets=i * 40,
            elapsed=elapsed,
        )
        (campaign / 'progress.json').write_text(json.dumps(row))
        previous = health.snapshot(tmp_path, status, previous, 900 + elapsed, db)
    assert 'step_rate_down_over_20_percent' in previous['warnings']
    assert 'powerwatch_unavailable' in previous['warnings']
    assert not db.exists()
    assert previous['rates']['targets_per_second'] == 0.4
    (campaign / 'status.json').write_text(
        json.dumps(dict(status='completed', phase='finished', heartbeat=1200))
    )
    last = health.snapshot(tmp_path, status, previous, 1201, db)
    assert not last['active'] and len(last['trace']) == 6 and 'history' not in last


def test_resources(tmp_path):
    path = tmp_path / 'db'
    with sqlite3.connect(path) as db:
        db.execute('create table samples(ts,power_source,thermal_state,cpu_idle,gpu_device,swapouts)')
        db.executemany(
            'insert into samples values (?,?,?,?,?,?)',
            [(50, 'AC Power', 'normal', 80, 70, 5), (115, 'Battery Power', 'serious', 60, None, 9)],
        )
    result, warnings = health.resources(120, path)
    assert result['cpu_mean_percent'] == 30 and result['gpu_mean_percent'] == 70
    assert warnings == ['battery_power', 'thermal_pressure', 'sampling_gap', 'swapouts_observed']
    assert result['swapouts_raw_delta'] == 4
    assert health.resources(220, path)[1] == ['missing_or_stale_powerwatch']


def test_evaluation_rates(campaign, tmp_path):
    (campaign / 'status.json').write_text(
        json.dumps(dict(status='running', phase='F-evaluate', deadline=2000, heartbeat=900))
    )
    previous = {}
    for i, phase in enumerate(['F-pilot', 'F-pilot', 'F-original']):
        row = dict(phase=phase, completed=i * 10, total=50, heartbeat=1000 + i * 5)
        (campaign / 'progress.json').write_text(json.dumps(row))
        previous = health.snapshot(tmp_path, status, previous, 1000 + i * 5, tmp_path / 'missing')
        if i == 1:
            assert previous['rates']['items_per_second'] == 2
        else:
            assert 'rates' not in previous


@pytest.mark.parametrize('prefix', ['challenge-date', 'replication-date'])
def test_nested_reference_is_visible_without_selecting_trial_dirs(tmp_path, prefix):
    root = tmp_path / 'runs'
    ref = root / f'{prefix}/qwen38'
    ref.mkdir(parents=True)
    trial = root / 'test/trial'
    trial.mkdir(parents=True)
    state = {}
    for ts, done in [(905, 5), (910, 15)]:
        row = dict(
            status='running',
            phase='evaluation',
            pid=os.getpid(),
            heartbeat=ts,
            completed_tasks=done,
            total_tasks=520,
        )
        for folder in (ref, trial):
            (folder / 'status.json').write_text(json.dumps(row))
        state = health.snapshot(tmp_path, status, state, ts, tmp_path / 'missing')
        assert state['active'] and state['run'] == f'{prefix}/qwen38'
        assert state['progress'] == dict(completed=done, total=520)
    assert state['rates']['items_per_second'] == 2


def test_transfer_rate_without_token_counter():
    assert health.rate(dict(step=250, elapsed=55), [dict(step=50, elapsed=15)]) == (
        {'steps_per_second': 5},
        [],
    )


def test_current_challenge_worker_only(campaign):
    (campaign / 'status.json').write_text(
        json.dumps(dict(status='running', phase='challenge', heartbeat=100, deadline=2000))
    )
    for worker in ('original', 'assisted', 'candidate', 'diagnostic', 'unrelated'):
        (campaign / 'progress.json').write_text(
            json.dumps(dict(phase=worker, heartbeat=995, completed=20, total=520))
        )
        state = status.summarize(campaign, 1000, [])
        assert ('progress' in state) == (worker != 'unrelated')


def test_training_projection_only_for_supported_recipes():
    assert (
        status.planned_updates(
            dict(module='fastcycle.study_options', recipe=dict(updates=10, arms=['x', 'y']))
        )
        == 20
    )
    assert (
        status.planned_updates(dict(module='fastcycle.study_joint', recipe=dict(updates={'a': 3, 'b': 4})))
        == 7
    )
    for updates in ({}, {'bad': False}, {'bad': -3}):
        assert (
            status.planned_updates(dict(module='fastcycle.study_joint', recipe=dict(updates=updates))) is None
        )
    assert status.planned_updates(dict(module='fastcycle.study_fallback', recipe=dict(updates=4800))) == 4800
    assert status.planned_updates(dict(module='fastcycle.study_fallback', recipe=dict(updates=True))) is None
    assert status.planned_updates(dict(module='other', recipe=dict(updates=10, arms=['x']))) is None
    state = dict(planned_updates=1000, budget_seconds_remaining_now=320, heartbeat_age_seconds=5)
    history = [dict(steps_per_second=n) for n in (10, 3, 2, 3, 3, 4)]
    assert health.projection(state, dict(step=100), history) == dict(
        planned_updates=1000, remaining_updates=900, estimated_update_seconds=300, estimated_spare_seconds=20
    )
    assert health.projection(state, dict(step=100), history[:2]) is None
    assert health.projection(dict(state, heartbeat_age_seconds=200), dict(step=100), history) is None


def test_rates_cannot_cross_evaluation_configurations(campaign, tmp_path):
    (campaign / 'status.json').write_text(
        json.dumps(dict(status='running', phase='composition', deadline=2000, heartbeat=900))
    )
    state = {}

    def sample(ts, done, **tags):
        row = dict(phase='composition', completed=done, total=200, heartbeat=ts, **tags)
        (campaign / 'progress.json').write_text(json.dumps(row))
        return health.snapshot(tmp_path, status, state, ts, tmp_path / 'missing')

    state = sample(1000, 10, arm='fp32-short', section='breadth')
    state = sample(1010, 20, arm='fp32-short', section='breadth')
    assert state['rates'] == {'items_per_second': 1.0}
    state = sample(1020, 30, arm='int8-short', section='breadth')
    assert 'rates' not in state
    state = sample(1030, 40, arm='int8-short', section='free')
    assert 'rates' not in state
    state = sample(1300, 50, arm='int8-short', section='free')
    assert 'rates' not in state
    state = sample(1310, 20, arm='int8-short', section='free')
    assert 'progress_regressed' in state['warnings']
    for ts in (1320, 1330):
        state = sample(ts, ts - 1250, arm='private-string', section=['unexpected'])
        assert 'private-string' not in json.dumps(state)
        assert state['evaluation_tags'] == {'arm': 'unknown', 'section': 'unknown'}
        assert 'rates' not in state


def test_depth_checks_reset_training_and_evaluation_rates(campaign, tmp_path):
    (campaign / 'status.json').write_text(
        json.dumps(
            dict(
                status='running',
                phase='depth',
                deadline=2000,
                heartbeat=800,
                training_tags={'arm': 'private'},
            )
        )
    )
    state = {}

    def sample(ts, arm='12-30123101', **fields):
        row = dict(phase='depth', heartbeat=ts, arm=arm, **fields)
        (campaign / 'progress.json').write_text(json.dumps(row))
        return health.snapshot(tmp_path, status, state, ts, tmp_path / 'missing')

    state = sample(900, step=20, elapsed=10)
    state = sample(910, step=40, elapsed=20)
    assert state['rates'] == {'steps_per_second': 2}
    state = sample(1000, step=120, elapsed=110)
    assert state['rates'] == {}
    state = sample(1010, arm='26-30123101', step=140, elapsed=120)
    assert state['rates'] == {}
    state = sample(1020, update=300, assessed=8)
    state = sample(1030, update=300, assessed=88)
    assert state['rates'] == {'items_per_second': 8}
    state = sample(1040, arm='private', update=300, assessed=168)
    assert 'rates' not in state and 'private' not in json.dumps(state)
    state = sample(1050, arm=[], update=300, assessed=3000)
    assert not state['progress']


def test_long_campaign_resets_per_arm(campaign, tmp_path):
    (campaign / 'status.json').write_text(
        json.dumps(dict(status='running', phase='long197', deadline=2000, heartbeat=800))
    )
    state = {}

    def sample(ts, arm, **fields):
        row = dict(phase='long197', heartbeat=ts, arm=arm, **fields)
        (campaign / 'progress.json').write_text(json.dumps(row))
        return health.snapshot(tmp_path, status, state, ts, tmp_path / 'missing')

    state = sample(901, 'large1', step=1700, elapsed=10, tokens=1234)
    state = sample(911, 'large1', step=1800, elapsed=20, tokens=2345)
    assert state['rates']['steps_per_second'] == 10
    state = sample(921, 'small1', step=1801, elapsed=21, tokens=8)
    assert not state['rates'] and 'progress_regressed' not in state['warnings']
    state = sample(931, 'small1', completed=8, total=128, update=600)
    state = sample(941, 'small1', completed=72, total=128, update=1200)
    assert 'rates' not in state
    state = sample(951, 'start', completed=128, total=1536, update=0)
    assert state['evaluation_tags'] == dict(arm='start', update=0)
    state = sample(961, 'untrusted', completed=256, total=1536, update='test')
    assert 'untrusted' not in json.dumps(state) and 'rates' not in state


def test_ablation_counts_and_guarded_rate_boundaries(campaign):
    from fastcycle.study_ablation import RECIPE

    plan = dict(module='fastcycle.study_ablation', recipe=RECIPE)
    assert status.planned_updates(plan) == 10800
    (campaign / 'plan.json').write_text(json.dumps(plan))
    (campaign / 'status.json').write_text(
        json.dumps(dict(status='running', phase='ablation', deadline=2000, heartbeat=800))
    )

    def sample(**row):
        (campaign / 'progress.json').write_text(json.dumps(dict(phase='ablation', heartbeat=900, **row)))
        return status.summarize(campaign, 910, [])

    for i, name in enumerate(RECIPE['arms']):
        prior = dict.fromkeys(RECIPE['arms'][:i], {})
        (campaign / 'training.json').write_text(json.dumps(prior))
        state = sample(step=i * 1800 + 1, arm=name)
        assert state['training_counts'] == dict(planned=6, completed=i)
        assert state['training_tags'] == dict(arm=name)
        assert sample(arm=name, completed=64, update=1800)['evaluation_tags'] == dict(arm=name, update=1800)
    assert sample(arm='ce1', step=1801)['training_tags']['arm'] == 'unknown'
    assert sample(arm='start', completed=128, update=0)['evaluation_tags']['arm'] == 'unknown'
    (campaign / 'training.json').write_text(json.dumps({'ce2': {}}))
    assert 'unexpected_fit_inventory' in sample(arm='ce2', step=10800)['warnings']


def test_learning_labels_reset_on_training_and_recall(campaign):
    from fastcycle.study_learning import RECIPE

    plan = dict(module='fastcycle.study_learning', recipe=RECIPE)
    assert status.planned_updates(plan) == 25600
    (campaign / 'plan.json').write_text(json.dumps(plan))
    (campaign / 'status.json').write_text(
        json.dumps(dict(status='running', phase='learning', deadline=2000, heartbeat=800))
    )
    (campaign / 'results.json').write_text(json.dumps(dict(fits={'raw1': {}})))

    def sample(**row):
        (campaign / 'progress.json').write_text(json.dumps(dict(phase='learning', heartbeat=900, **row)))
        return status.summarize(campaign, 910, [])

    state = sample(step=3201, arm='clean1')
    assert state['training_tags'] == dict(arm='clean1')
    assert state['training_counts'] == dict(planned=8, completed=1)
    assert (
        sample(arm='clean1', stage='recall', completed=8, total=288)['evaluation_tags']['stage'] == 'recall'
    )
    assert (
        sample(arm='start', stage='development', completed=8, total=1021)['evaluation_tags']['arm']
        == 'unknown'
    )
    assert sample(arm=[], stage='private', completed=8, total=288)['evaluation_tags']['stage'] == 'unknown'


def test_recall_excludes_parent_from_fit_counts(campaign):
    from fastcycle.study_recall import RECIPE

    plan = dict(module='fastcycle.study_recall', recipe=RECIPE)
    (campaign / 'plan.json').write_text(json.dumps(plan))
    (campaign / 'status.json').write_text(
        json.dumps(dict(status='running', phase='recall', deadline=2000, heartbeat=800))
    )
    (campaign / 'results.json').write_text(json.dumps({'start': {}, 'blocked1': {}}))
    (campaign / 'progress.json').write_text(
        json.dumps(dict(phase='recall', heartbeat=900, arm='spaced1', step=961))
    )
    state = status.summarize(campaign, 910, [])
    assert state['training_counts'] == dict(planned=6, completed=1)
    assert state['training_tags'] == dict(arm='spaced1')
    assert state['planned_updates'] == 5760
    (campaign / 'progress.json').write_text(
        json.dumps(dict(phase='recall', heartbeat=900, arm='spaced1', stage='probe', completed=8, total=576))
    )
    assert status.summarize(campaign, 910, [])['evaluation_tags'] == dict(arm='spaced1', stage='probe')


def test_cache_filter_and_selection_labels(campaign):
    from fastcycle import study_cache, study_filter

    def sample(phase, **row):
        (campaign / 'status.json').write_text(
            json.dumps(dict(status='running', phase=phase, deadline=2000, heartbeat=800))
        )
        (campaign / 'progress.json').write_text(json.dumps(dict(phase=phase, heartbeat=900, **row)))
        return status.summarize(campaign, 910, [])

    for phase, recipe, records, arm, step in (
        ('cache', study_cache.RECIPE, ['start', 'fixed1'], 'varied1', 961),
        ('filter', study_filter.RECIPE, ['filter1'], 'filter2', 3201),
    ):
        (campaign / 'plan.json').write_text(
            json.dumps(dict(module='fastcycle.study_' + phase, recipe=recipe))
        )
        (campaign / 'results.json').write_text(json.dumps(dict.fromkeys(records, {})))
        state = sample(phase, arm=arm, step=step)
        assert state['training_counts'] == dict(planned=len(recipe['arms']), completed=1)
        assert state['training_tags'] == dict(arm=arm)
        assert sample(phase, arm=arm, step=step - 1)['training_tags']['arm'] == 'unknown'
    for phase, arm, stage, total in (
        ('cache', 'direct1', 'probe', 1056),
        ('filter', 'filter1', 'development', 1021),
        ('evening', 'candidate', 'choices', 250),
        ('merge', 'shared', 'other', 298),
    ):
        assert sample(phase, arm=arm, stage=stage, completed=1, total=total)['evaluation_tags'] == dict(
            arm=arm, stage=stage
        )
        assert sample(phase, arm=['private'], stage=stage, completed=1, total=total)[
            'evaluation_tags'
        ] == dict(arm='unknown', stage='unknown')


def test_short_fit_windows_are_bounded_and_do_not_mix_arms(campaign):
    folder = campaign / 'direct2'
    folder.mkdir()
    path = folder / 'steps.jsonl'
    state = dict(
        phase='cache', training_tags=dict(arm='direct2'), progress=dict(step=3380), heartbeat_age_seconds=1
    )

    def sample():
        return health.update_windows(campaign, state, status.FIT_PLANS)

    def journal():
        return ''.join(
            json.dumps(dict(step=i, seconds=i + max(0, i - 400), private='x' * 256)) + '\n'
            for i in range(1, 502)
        )

    path.write_text('broken prefix' * 22000 + '\n' + journal() + '{"partial":')
    assert sample() == dict(fit_step=500, steps_per_second=0.5, prior_median=1.0, slowdown=True)
    path.write_text(journal().replace('"step": 320', '"step": 321'))
    assert sample() is None
    path.write_text(journal().replace('"seconds": 300', '"seconds": NaN'))
    assert sample() is None
    path.write_text(journal())
    state['training_tags']['arm'] = 'fixed1'
    assert sample() is None
    state['training_tags']['arm'] = 'direct2'
    state['heartbeat_age_seconds'] = 181
    assert sample() is None


def test_last_rate_requires_same_stage_and_fit():
    state = dict(active=True, run='a', phase='cache', training_tags={'arm': 'fixed1'})
    assert health.matching_sample(state, state)
    assert not health.matching_sample(state, dict(state, training_tags={'arm': 'fixed2'}))
    assert not health.matching_sample(state, dict(state, active=False))
    unknown = dict(state, training_tags={'arm': 'unknown'})
    assert not health.matching_sample(unknown, unknown)
    assert not health.matching_sample(state, dict(state, evaluation_tags={'arm': 'fixed1'}))


def test_curriculum_status_counts_fits_only(campaign):
    from fastcycle.study_curriculum import RECIPE

    (campaign / 'plan.json').write_text(json.dumps(dict(module='fastcycle.study_curriculum', recipe=RECIPE)))
    (campaign / 'results.json').write_text(json.dumps(dict(difficulty='hash', fits={'sorted1': {}})))
    (campaign / 'status.json').write_text(
        json.dumps(dict(status='running', phase='curriculum', deadline=2000, heartbeat=800))
    )
    (campaign / 'progress.json').write_text(
        json.dumps(dict(phase='curriculum', heartbeat=900, arm='sorted2', step=3220))
    )
    state = status.summarize(campaign, 910, [])
    assert state['training_counts'] == dict(planned=2, completed=1)
    assert state['training_tags'] == dict(arm='sorted2')
    assert state['planned_updates'] == 6400


def test_acquisition_status_tracks_crossover_and_short_windows(campaign):
    from fastcycle.study_acquisition import ARMS, RECIPE

    assert tuple(ARMS) == status.ACQUISITION_ORDER
    (campaign / 'plan.json').write_text(json.dumps(dict(module='fastcycle.study_acquisition', recipe=RECIPE)))
    (campaign / 'status.json').write_text(
        json.dumps(dict(status='running', phase='acquisition', heartbeat=800, deadline=2000))
    )
    (campaign / 'results.json').write_text(json.dumps({'start': {}, ARMS[0]: {}}))

    def sample(**row):
        (campaign / 'progress.json').write_text(json.dumps(dict(phase='acquisition', heartbeat=900, **row)))
        return status.summarize(campaign, 910, [])

    state = sample(step=684, arm=ARMS[1])
    assert state['training_counts'] == dict(completed=1, planned=16)
    assert state['planned_updates'] == 6144
    folder = campaign / ARMS[1]
    folder.mkdir()
    (folder / 'steps.jsonl').write_text(
        ''.join(json.dumps(dict(step=i, seconds=i + max(0, i - 250))) + '\n' for i in range(1, 301))
    )
    window = health.update_windows(campaign, state, status.FIT_PLANS)
    assert window['fit_step'] == 300 and window['slowdown']
    assert sample(arm=ARMS[1], stage='probe', completed=8, total=768)['evaluation_tags']['arm'] == ARMS[1]
    assert sample(arm=ARMS[0], step=684)['training_tags']['arm'] == 'unknown'


def test_idle_battery_warning_and_observed_history(tmp_path):
    db = tmp_path / 'telemetry'
    (tmp_path / 'runs').mkdir()
    with sqlite3.connect(db) as conn:
        conn.execute(
            'create table samples(ts,power_source,thermal_state,battery_percent,battery_flow_w,gpu_device)'
        )
        conn.executemany(
            'insert into samples values (?,?,?,?,?,?)',
            [(i, 'AC Power', 'normal', 70 - i // 60, -10, 99) for i in range(0, 301, 15)],
        )
    result = health.snapshot(tmp_path, status, {}, 300, db)
    assert not result['active'] and 'battery_draining_on_ac' in result['warnings']
    assert result['trace'][-1]['battery']['percent'] == 65
    with sqlite3.connect(db) as conn:
        conn.execute('delete from samples where ts between 100 and 200')
        conn.execute('update samples set battery_percent=null where ts=255')
        conn.execute("update samples set power_source='Battery Power', battery_percent=45 where ts=270")
        conn.execute('update samples set battery_flow_w=6 where ts=285')
    window = health.battery_window(300, db, 5)
    assert window == dict(
        minutes=5,
        samples=13,
        invalid=1,
        gaps_over_45s=1,
        largest_gap_seconds=120,
        first_ts=0,
        last_ts=300,
        first_percent=70,
        last_percent=65,
        minimum_percent=45,
        minimum_ts=270,
        maximum_percent=70,
        on_ac=12,
        draining_on_ac=11,
    )
    assert health.battery_window(600, db, 2) == dict(
        minutes=2, samples=0, invalid=0, gaps_over_45s=1, largest_gap_seconds=120
    )
    assert (
        'missing_or_invalid_battery_telemetry'
        in health.snapshot(tmp_path, status, result, 600, db)['warnings']
    )


def test_low_charge_remains_visible_when_flow_turns_positive(tmp_path):
    db = tmp_path / 'telemetry'
    (tmp_path / 'runs').mkdir()
    with sqlite3.connect(db) as conn:
        conn.execute(
            'create table samples(ts,power_source,thermal_state,battery_percent,battery_flow_w,gpu_device)'
        )
        conn.executemany(
            'insert into samples values (?,?,?,?,?,?)',
            [(i, 'AC Power', 'normal', 7, 0.9, 97) for i in range(0, 301, 15)],
        )
    result = health.snapshot(tmp_path, status, {}, 300, db)
    assert result['warnings'] == ['battery_at_or_below_floor']
    assert result['battery']['blockers'] == ['battery_at_or_below_floor', 'gpu_busy']
    assert result['battery']['admission'] == 'stop'
    with sqlite3.connect(db) as conn:
        conn.execute('update samples set battery_percent=59, gpu_device=25')
    row = health.battery_status(300, db)
    assert row['blockers'] == ['insufficient_charge'] and row['admission'] == 'wait'
    with sqlite3.connect(db) as conn:
        conn.execute('update samples set battery_percent=60')
    row = health.battery_status(300, db)
    assert row['blockers'] == [] and row['admission'] == 'run'


def test_forecast_includes_whole_fits_not_just_update_time(campaign):
    order = status.BINDING_ORDER
    state = dict(
        phase='binding',
        training_counts=dict(planned=len(order), completed=2),
        budget_seconds_remaining_now=1500,
        heartbeat_age_seconds=1,
    )
    assert health.fit_projection(campaign, state, order, 350) is None
    for name, t in zip(('start', *order[:2]), (100, 190, 300), strict=True):
        folder = campaign / name
        folder.mkdir()
        journal = folder / 'development.jsonl'
        journal.write_text('unreadable')
        os.utime(journal, (t, t))
    assert health.fit_projection(campaign, state, order, 350) == dict(
        completed_fits=2,
        median_fit_seconds=100,
        estimated_remaining_seconds=1350,
        estimated_spare_seconds=150,
    )
    assert health.fit_projection(campaign, state, order, 500)['estimated_remaining_seconds'] == 1300
    assert health.fit_projection(campaign, state, order, 299) is None
    assert health.fit_projection(campaign, state | dict(battery_rest_age_seconds=0), order, 350) is None
    assert health.fit_projection(campaign, state | dict(heartbeat_age_seconds=181), order, 350) is None
    (campaign / order[0] / 'development.jsonl').unlink()
    (campaign / order[0] / 'development.jsonl').symlink_to(campaign / 'status.json')
    assert health.fit_projection(campaign, state, order, 350) is None


def test_minute_reader_separates_cpu_from_gpu_limits(campaign, tmp_path, monkeypatch):
    (campaign / 'status.json').write_text(
        json.dumps(dict(status='running', phase='memory', deadline=2000, heartbeat=100))
    )
    (campaign / 'plan.json').write_text(
        json.dumps(dict(module='fastcycle.study_memory', recipe=dict(device='cpu')))
    )
    monkeypatch.setattr(health, 'resources', lambda *args: ({}, []))
    monkeypatch.setattr(health, 'power_mode', lambda: 1)
    for pct, expected in [(40, []), (30, ['cpu_battery_rest']), (25, ['cpu_battery_at_or_below_floor'])]:
        monkeypatch.setattr(
            health, 'battery_status', lambda *args: dict(percent=pct, blockers=['battery_at_or_below_floor'])
        )
        result = health.snapshot(tmp_path, status, {}, 100, tmp_path / 'missing')
        assert result['reserve_policy'] == 'cpu' and result['warnings'] == expected
    for stage in ['encode-a', 'encode-b', 'probes', 'private-value']:
        (campaign / 'progress.json').write_text(
            json.dumps(dict(phase='memory', heartbeat=101, stage=stage, completed=8, total=384))
        )
        assert status.summarize(campaign, 102, [])['evaluation_tags']['stage'] == (
            'unknown' if stage == 'private-value' else stage
        )


def test_multihead_eta_is_based_on_two_check_periods():
    def sample(n):
        return dict(
            active=True,
            run='test',
            phase='weighting',
            worker='weighting',
            power_mode=1,
            progress=dict(completed=n, total=1152),
            sample_time=2 * n,
            evaluation_tags=dict(arm='all', stage='probe'),
        )

    state = dict(
        heartbeat_age_seconds=5,
        budget_seconds_remaining_now=1800,
        training_counts=dict(planned=48, completed=48),
    )
    trace = [sample(n) for n in range(8, 201, 32)]
    current = sample(200)
    summary = health.shared_probe(state, current, trace)
    assert summary == dict(
        heads=48,
        answers_completed=9600,
        answers_planned=55296,
        direct_checks_completed=1152,
        sampled_prompts=192,
        answers_per_second=24,
        estimated_remaining_seconds=1904,
        estimated_spare_seconds=-104,
    )
    assert health.shared_probe(state, sample(96), [])['direct_checks_completed'] == 384
    assert health.shared_probe(state, sample(1152), [])['direct_checks_completed'] == 4608
    for change in (
        dict(worker='other'),
        dict(power_mode=2),
        dict(battery_rest_age_seconds=1),
        dict(sample_time=5),
        dict(progress={'total': 1152, 'completed': 240}),
    ):
        modified = [*trace[:3], trace[3] | change, *trace[4:]]
        assert 'estimated_remaining_seconds' not in health.shared_probe(state, current, modified)
    for change in (
        dict(heartbeat_age_seconds=181),
        dict(battery_rest_age_seconds=2),
        dict(training_counts={}),
    ):
        assert health.shared_probe(state | change, current, trace) is None


def test_cpu_rest_explanation_tracks_worker_hysteresis():
    from fastcycle.cpu_reserve import action

    ok = dict(
        ac=True,
        thermal='normal',
        normal=True,
        continuous=True,
        seconds=180,
        samples=4,
        percent=35,
        delta_points=0,
        flow_w=-2,
        gpu_percent=100,
    )
    for change in (
        {},
        dict(ac=False),
        dict(normal=False, thermal='fair'),
        dict(continuous=False),
        dict(seconds=160),
        dict(samples=3),
        dict(percent=34),
        dict(delta_points=-1),
        dict(flow_w=-2.01),
        dict(flow_w=-16, percent=100),
    ):
        row = ok | change
        assert bool(health.cpu_resume_blockers(row)) == (action(row, True) != 'run')
    assert health.cpu_resume_blockers({}) == ['missing_telemetry']


def test_wait_keeps_durable_counts_but_suppresses_rate(campaign, tmp_path, monkeypatch):
    (campaign / 'status.json').write_text(
        json.dumps(dict(status='running', phase='position', heartbeat=100, deadline=2000))
    )
    (campaign / 'plan.json').write_text(
        json.dumps(dict(module='fastcycle.study_position', recipe=dict(device='cpu')))
    )
    (campaign / 'progress.json').write_text(
        json.dumps(
            dict(
                phase='position',
                stage='probe',
                arm='neighbors',
                completed=576,
                total=1152,
                heartbeat=850,
                text='private',
            )
        )
    )
    (campaign / 'battery.jsonl').write_text(json.dumps(dict(state='rest', at=999)) + '\n')
    monkeypatch.setattr(health, 'resources', lambda *args: ({}, []))
    monkeypatch.setattr(health, 'power_mode', lambda: 1)
    monkeypatch.setattr(health, 'battery_status', lambda *args: dict(percent=100))
    result = health.snapshot(tmp_path, status, {}, 1000, tmp_path / 'missing')
    assert result['last_progress_before_rest'] == dict(completed=576, total=1152)
    assert not result['progress'] and 'shared_probe' not in result and 'rates' not in result
    assert result['cpu_resume_blockers'] == ['missing_telemetry']
    assert result['budget_seconds_remaining_now'] == 1000
    assert 'battery_rest_near_deadline' not in result['warnings']
    (campaign / 'battery.jsonl').write_text(json.dumps(dict(state='rest', at=1939)) + '\n')
    waiting = health.snapshot(tmp_path, status, result, 1940, tmp_path / 'missing')
    assert waiting['budget_seconds_remaining_now'] == 60
    assert 'battery_rest_near_deadline' in waiting['warnings']


def test_sustained_charge_loss_includes_a_brief_recovery(tmp_path):
    db = tmp_path / 'telemetry'
    (tmp_path / 'runs').mkdir()
    with sqlite3.connect(db) as conn:
        conn.execute(
            'create table samples(ts,power_source,thermal_state,battery_percent,battery_flow_w,gpu_device)'
        )
        conn.executemany(
            'insert into samples values (?,?,?,?,?,?)',
            [(i, 'AC Power', 'normal', 100 - i // 450, -10 if i < 780 else 2, 0) for i in range(0, 901, 15)],
        )
    result = health.snapshot(tmp_path, status, {}, 900, db)
    assert result['warnings'] == ['sustained_charge_loss_on_ac']
    assert result['battery']['flow_w'] == 2
    assert result['ac_trend_15m'] == dict(
        observed_seconds=900,
        delta_points=-2,
        mean_battery_w=-8.3,
        net_battery_wh=-2.075,
    )
    with sqlite3.connect(db) as conn:
        conn.execute("update samples set power_source='Battery Power' where ts=30")
    result = health.snapshot(tmp_path, status, {}, 900, db)
    assert 'ac_trend_15m' not in result and not result['warnings']


def test_ac_integration_weights_time_and_never_fills_gaps(tmp_path):
    db = tmp_path / 'telemetry'
    with sqlite3.connect(db) as conn:
        conn.execute('create table samples(ts,power_source,battery_percent,battery_flow_w)')
        conn.executemany(
            "insert into samples values (?, 'AC Power', 85, ?)",
            [(1, 0), (11, 12), (51, 12), (59, 0)],
        )
    result = health.battery_window(60, db, 1)
    assert result['ac_trend'] == dict(
        observed_seconds=58,
        delta_points=0,
        mean_battery_w=10.14,
        net_battery_wh=0.163,
    )
    for stmt in [
        'insert into samples select * from samples where ts=11',
        'update samples set battery_percent=null where ts=11',
        'update samples set battery_flow_w=301 where ts=11',
        'delete from samples where ts=11',
    ]:
        with sqlite3.connect(db) as conn:
            conn.execute(stmt)
            conn.commit()
        assert 'ac_trend' not in health.battery_window(60, db, 1)
        with sqlite3.connect(db) as conn:
            conn.execute('delete from samples where ts=11')
            conn.execute("insert into samples values (11, 'AC Power', 85, 12)")
    assert 'ac_trend' not in health.battery_window(110, db, 1)


def test_malformed_resource_values_do_not_hide_liveness(tmp_path):
    path = tmp_path / 'db'
    with sqlite3.connect(path) as db:
        db.execute('create table samples(ts,power_source,thermal_state,cpu_idle,gpu_device,swapouts)')
        db.executemany(
            'insert into samples values (?,?,?,?,?,?)',
            [
                (50, 'AC Power', 'normal', 70, 50, 5),
                (80, 'AC Power', 'normal', -1, float('inf'), 'bad'),
                (110, 'AC Power', 'normal', 'bad', 70, 7),
            ],
        )
    result, warnings = health.resources(120, path)
    assert result['cpu_mean_percent'] == 30 and result['gpu_mean_percent'] == 60
    assert result['swapouts_raw_delta'] is None
    assert warnings == ['invalid_cpu_readings', 'invalid_gpu_readings']
    json.dumps(result, allow_nan=False)
    with sqlite3.connect(path) as db:
        db.execute("update samples set ts='bad' where ts=110")
    assert health.resources(120, path) == ({}, ['missing_or_stale_powerwatch'])


def test_tandem_monitor(campaign, tmp_path):
    (campaign / 'status.json').write_text(
        json.dumps(
            dict(status='running', phase='tandem', heartbeat=100, deadline=2000, tracks={'private': 'label'})
        )
    )
    tracks = {
        '98m': dict(step=180, tokens=200000, seconds=60, saved=10, private='label'),
        '351m': dict(step=50, tokens=70000, seconds=60, saved=10),
    }
    row = dict(phase='tandem', stage='training', tracks=tracks, step=230, tokens=270000, heartbeat=990)

    def observe():
        (campaign / 'progress.json').write_text(json.dumps(row))
        return status.summarize(campaign, 1000, [])

    state = observe()
    assert 'private' not in json.dumps(state['tracks'])
    assert set(state['tracks']) == {'98m', '351m'}
    first = health.snapshot(tmp_path, status, {}, 1000, tmp_path / 'missing')
    assert first['tracks']['98m']['share_percent'] == 50
    tracks['98m'].update(step=210, tokens=226000, seconds=70)
    row.update(step=260, tokens=296000)
    assert observe()['tracks']['98m']['step'] == 210
    second = health.snapshot(tmp_path, status, first, 1001, tmp_path / 'missing')
    assert second['tracks']['98m']['active_tokens_per_second'] == 2600
    assert 'uneven_training_time' in second['warnings']
    assert '98m_progress_regressed' in health.track_rates(state['tracks'], second['tracks'])[1]
    for k, v in [('step', 0), ('seconds', float('nan')), ('saved', 500), ('tokens', True)]:
        old = tracks['98m'][k]
        tracks['98m'][k] = v
        assert 'tracks' not in observe()
        tracks['98m'][k] = old
    row.update(stage='evaluation', arm='351m-end', completed=25, total=712)
    assert observe()['evaluation_tags'] == {'arm': '351m-end'}
    row.update(arm='private')
    assert observe()['evaluation_tags'] == {'arm': 'unknown'}
