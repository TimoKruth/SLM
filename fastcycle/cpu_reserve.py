"""Charge-aware admission and cooperative pacing for sustained CPU experiments."""

import json
import time
from collections import Counter

from benchmark_eval.storage import sha
from screening.prepare import need
from tools.screen_report import read

from .power_budget import sample

DELAYS = {'run': 0, 'pace': 4, 'rest': 10, 'stop': 0}


def action(row, resting=False):
    if (
        not row['ac']
        or not row['continuous']
        or row['seconds'] < 180
        or row['samples'] < 4
        or row['thermal'] not in ('normal', 'fair')
        or row['percent'] <= 25
    ):
        return 'stop'
    if (
        not row['normal']
        or row['percent'] <= 30
        or row['flow_w'] < -15
        or (resting and (row['percent'] < 35 or row['delta_points'] < 0 or row['flow_w'] < -2))
    ):
        return 'rest'
    if row['flow_w'] < -5 or row['delta_points'] <= -2:
        return 'pace'
    return 'run'


class Guard:
    def __init__(self, run, tick, end, clock=time, reader=sample):
        self.path = run / 'battery.jsonl'
        self.tick = tick
        self.end = end
        self.clock = clock
        self.reader = reader
        self.next = 0
        self.first = True
        self.rest = False

    def check(self):
        self.tick()
        need(self.clock.time() < self.end, 'CPU cutoff')

    def __call__(self):
        self.check()
        if self.clock.monotonic() < self.next:
            return
        while True:
            row = self.reader(self.clock.time())
            state = action(row, self.first or self.rest)
            need(not self.first or state == 'run', 'CPU admission changed')
            self.first = False
            self.rest = state == 'rest'
            with self.path.open('a') as out:
                out.write(json.dumps(dict(**row, at=self.clock.time(), state=state), allow_nan=False) + '\n')
            need(state != 'stop', 'CPU reserve exhausted')
            start = self.clock.monotonic()
            self.next = start + 10
            until = start + DELAYS[state]
            while (remaining := until - self.clock.monotonic()) > 0:
                self.check()
                self.clock.sleep(min(1, remaining))
            self.check()
            if not self.rest:
                return


def audit(run, results, cutoff):
    path = run / 'battery.jsonl'
    auth = read(run / 'authorization.json')
    end = read(run / 'status.json')['heartbeat']
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    need(
        len(rows) >= 2 and sha(path) == results['power_digest'] and results['device'] == 'cpu',
        'Unverified CPU telemetry',
    )
    previous = auth['start']
    rest = True
    for i, r in enumerate(rows):
        need(
            previous <= r['at'] <= end <= auth['deadline'] <= cutoff and -5 <= r['at'] - r['ts'] <= 46,
            'Timing drift',
        )
        need(action(r, rest) == r['state'] != 'stop' and (i > 0 or r['state'] == 'run'), 'CPU reserve drift')
        rest = r['state'] == 'rest'
        previous = r['at']
    return dict(
        start=rows[0]['percent'],
        minimum=min(r['percent'] for r in rows),
        end=rows[-1]['percent'],
        states=Counter(r['state'] for r in rows),
        paced_seconds=sum(DELAYS[r['state']] for r in rows),
        max_gap=round(max(b['at'] - a['at'] for a, b in zip(rows, rows[1:])), 3),
        digest=results['power_digest'],
    )
