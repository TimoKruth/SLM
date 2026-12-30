import sqlite3

import pytest

from fastcycle.power_budget import Pacer, action, sample
from tools.cycle_health import battery_status


def fixture(path, level=70, flow=10):
    with sqlite3.connect(path) as db:
        db.execute(
            'create table samples(ts,power_source,thermal_state,battery_percent,battery_flow_w,gpu_device)'
        )
        db.executemany(
            'insert into samples values (?,?,?,?,?,?)',
            [(i, 'AC Power', 'normal', level, flow, 5) for i in range(0, 301, 15)],
        )
    return sample(300, path)


def test_drain_despite_ac(tmp_path):
    path = tmp_path / 'db'
    row = fixture(path, flow=-21)
    assert action(row, starting=True) == 'wait'
    assert action(row) == 'pace'
    assert battery_status(300, path)['draining_on_ac']
    assert battery_status(350, path)['admission'] == 'stop'
    assert battery_status(300, tmp_path / 'missing')['admission'] == 'stop'


def test_never_treat_low_charge_or_busy_gpu_as_idle(tmp_path):
    row = fixture(tmp_path / 'db')
    assert action(row, starting=True) == 'run'
    for k, v in [('percent', 58), ('gpu_percent', 95), ('delta_points', -1), ('normal', False)]:
        assert action(row | {k: v}, starting=True) == 'wait'
    assert action(row | {'percent': 55}) == 'rest'
    assert action(row | {'percent': 59}, resting=True) == 'rest'
    assert action(row | {'percent': 60}, resting=True) == 'run'
    for k, v in [
        ('ac', False),
        ('thermal', 'serious'),
        ('percent', 45),
        ('continuous', False),
        ('samples', 1),
    ]:
        assert action(row | {k: v}) == 'stop'


def test_invalid_or_discontinuous_readings(tmp_path):
    path = tmp_path / 'db'
    fixture(path)
    with sqlite3.connect(path) as db:
        db.execute('delete from samples where ts between 100 and 200')
    assert action(sample(300, path)) == 'stop'
    with sqlite3.connect(path) as db:
        db.execute('update samples set battery_flow_w=NULL where ts=300')
    with pytest.raises(ValueError):
        sample(300, path)


class Clock:
    def __init__(self):
        self.now = 300

    def time(self):
        return self.now

    monotonic = time

    def sleep(self, delay):
        self.now += delay


def test_pacing_recovers_or_stops_without_an_update(tmp_path):
    row = fixture(tmp_path / 'db')
    clock = Clock()
    rows = iter(
        [row | {'percent': 55}, row | {'percent': 58}, row, row | {'flow_w': -20}, row | {'ac': False}]
    )
    guard = Pacer(tmp_path, lambda: None, 400, lambda t: next(rows), clock)
    guard()
    assert clock.time() == 320
    clock.sleep(10)
    guard()
    assert clock.time() == 334
    clock.sleep(6)
    with pytest.raises(ValueError, match='guard'):
        guard()


def test_stop_while_resting(tmp_path):
    row = fixture(tmp_path / 'db', level=50)
    clock = Clock()

    def tick():
        if clock.time() >= 302:
            raise RuntimeError('STOP')

    with pytest.raises(RuntimeError, match='STOP'):
        Pacer(tmp_path, tick, 400, lambda t: row, clock)()
    assert clock.time() == 302


def test_recharge_requires_headroom_and_respects_absolute_cutoff(tmp_path):
    row = fixture(tmp_path / 'db')
    assert action(row | {'gpu_percent': 99}, resting=True) == 'rest'
    assert action(row | {'flow_w': -20}, resting=True) == 'rest'
    clock = Clock()
    with pytest.raises(ValueError, match='Absolute cutoff'):
        Pacer(tmp_path, lambda: None, 303, lambda t: row | {'percent': 50}, clock)()
    assert clock.time() == 303


def test_first_logged_sample_must_pass_admission(tmp_path):
    row = fixture(tmp_path / 'db')
    clock = Clock()
    rows = iter([row | {'gpu_percent': 90}, row, row | {'gpu_percent': 99}])
    guard = Pacer(tmp_path, lambda: None, 340, lambda t: next(rows), clock, require_admission=True)
    with pytest.raises(ValueError, match='before first work'):
        guard()
    assert not (tmp_path / 'battery.jsonl').exists()
    guard()
    clock.sleep(10)
    guard()
    assert len((tmp_path / 'battery.jsonl').read_text().splitlines()) == 2


def test_pacing_cannot_return_at_absolute_cutoff(tmp_path):
    row = fixture(tmp_path / 'db', flow=-20)
    clock = Clock()
    with pytest.raises(ValueError, match='Absolute cutoff'):
        Pacer(tmp_path, lambda: None, 304, lambda t: row, clock)()
    assert clock.time() == 304
