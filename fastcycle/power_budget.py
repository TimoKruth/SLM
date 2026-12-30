"""Read-only battery trend and cooperative pacing for supervised experiments on AC."""

import math
import sqlite3
import time
from pathlib import Path
from statistics import mean

DATABASE = Path.home() / 'Library/Application Support/PowerWatch/data/powerwatch.sqlite3'
START = 60
REST = 55
FLOOR = 45


def sample(now, database=DATABASE):
    """Positive battery flow means net charging. Never infer that from the AC flag."""
    with sqlite3.connect(database.as_uri() + '?mode=ro', uri=True, timeout=1) as db:
        db.execute('PRAGMA query_only=ON')
        data = db.execute(
            'SELECT ts, power_source, thermal_state, battery_percent, battery_flow_w, gpu_device '
            'FROM samples WHERE ts>=? ORDER BY ts',
            (now - 300,),
        ).fetchall()
    if not data or not -5 <= now - data[-1][0] <= 45:
        raise ValueError('Battery telemetry missing or stale')
    last = data[-1]
    recent = [row for row in data if row[0] >= now - 90]
    for row in recent:
        if not all(isinstance(x, (float, int)) and math.isfinite(x) for x in row[3:]):
            raise ValueError('Invalid battery or GPU telemetry')
        if not (0 <= row[3] <= 100 and -300 <= row[4] <= 300 and 0 <= row[5] <= 100):
            raise ValueError('Telemetry outside physical range')
    if not isinstance(data[0][3], (float, int)) or not 0 <= data[0][3] <= 100:
        raise ValueError('Missing initial level')
    continuous = all(0 < b[0] - a[0] <= 45 for a, b in zip(data, data[1:]))
    return dict(
        ts=last[0],
        percent=last[3],
        flow_w=round(mean(r[4] for r in recent), 2),
        gpu_percent=round(mean(r[5] for r in recent), 2),
        seconds=round(last[0] - data[0][0], 1),
        delta_points=last[3] - data[0][3],
        samples=len(recent),
        continuous=continuous,
        ac=all(r[1] == 'AC Power' for r in recent),
        normal=all(r[2] == 'normal' for r in recent),
        thermal=last[2],
    )


def blockers(row):
    """Separate conditions requiring a stop from those that only prevent a start."""
    stop, wait = [], []
    if not row['ac']:
        stop.append('mains_unstable')
    if row['percent'] <= FLOOR:
        stop.append('battery_at_or_below_floor')
    elif row['percent'] < START:
        wait.append('insufficient_charge')
    if row['thermal'] not in ('normal', 'fair'):
        stop.append('thermal_pressure')
    elif not row['normal']:
        wait.append('thermal_recovery')
    if not row['continuous'] or row['samples'] < 4 or row['seconds'] < 180:
        stop.append('insufficient_telemetry')
    if row['gpu_percent'] > 25:
        wait.append('gpu_busy')
    if row['delta_points'] < 0:
        wait.append('charge_falling')
    if row['flow_w'] < -2:
        wait.append('negative_battery_flow')
    return stop, wait


def action(row, *, starting=False, resting=False):
    """A reserve, hysteresis and measured flow protect against drain on a small adapter."""
    stop, wait = blockers(row)
    if stop:
        return 'stop'
    if (starting or resting) and wait:
        return 'wait' if starting else 'rest'
    if row['percent'] <= REST or not row['normal']:
        return 'rest'
    if row['flow_w'] < -5 or row['delta_points'] <= -2:
        return 'pace'
    return 'run'


class Pacer:
    """Check at synchronized work boundaries. Rest never resets either budget clock."""

    def __init__(self, run, tick, end, read=sample, clock=time, period=10, *, require_admission=False):
        self.tick, self.end, self.read, self.clock = tick, end, read, clock
        self.period = period
        self.next = 0
        self.resting = False
        self.require_admission = require_admission
        self.path = run / 'battery.jsonl'

    def __call__(self):
        import json

        while True:
            self.tick()
            if self.clock.time() >= self.end:
                raise ValueError('Absolute cutoff')
            if self.clock.monotonic() < self.next:
                return
            row = self.read(self.clock.time())
            if self.require_admission:
                if action(row, starting=True) != 'run':
                    raise ValueError('Power changed before first work')
                self.require_admission = False
            state = action(row, resting=self.resting)
            self.resting = state == 'rest'
            delay = {'stop': 0, 'rest': self.period, 'pace': self.period * 0.4, 'run': 0}[state]
            with self.path.open('a') as out:
                out.write(
                    json.dumps(dict(**row, at=self.clock.time(), state=state, delay=delay), allow_nan=False)
                    + '\n'
                )
            if state == 'stop':
                raise ValueError('Power or telemetry guard')
            self.next = self.clock.monotonic() + self.period
            until = self.clock.monotonic() + delay
            while self.clock.monotonic() < until:
                self.tick()
                if self.clock.time() >= self.end:
                    raise ValueError('Absolute cutoff')
                self.clock.sleep(max(0, min(1, until - self.clock.monotonic())))
            if not self.resting:
                self.tick()
                if self.clock.time() >= self.end:
                    raise ValueError('Absolute cutoff')
                return
