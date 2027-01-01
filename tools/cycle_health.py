"""Read-only local throughput and liveness monitor. No model or training imports."""

import argparse
import importlib.util
import json
import math
import os
import re
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from statistics import median


def reader(script):
    spec = importlib.util.spec_from_file_location('campaign_status', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def power_mode():
    try:
        text = subprocess.check_output(['/usr/bin/pmset', '-g'], text=True, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r'^\s*powermode\s+(\d+)', text, re.MULTILINE)
    return int(match[1]) if match else None


def battery_status(now, database):
    """Include the charge trend even between campaigns and while macOS reports AC."""
    location = Path(__file__).resolve()
    path = location.with_name('power_budget.py')
    if not path.is_file():
        path = location.parents[1] / 'fastcycle/power_budget.py'
    try:
        power = reader(path)
        row = power.sample(now, database)
        stop, wait = power.blockers(row)
        return dict(
            **row,
            admission=power.action(row, starting=True),
            blockers=stop + wait,
            draining_on_ac=row['ac'] and row['flow_w'] < -5,
        )
    except (OSError, sqlite3.Error, ValueError, TypeError):
        return dict(admission='stop', reason='missing_or_invalid_battery_telemetry')


def battery_window(now, database, minutes):
    """Report observed charge extrema and sampling gaps, without filling missing periods."""
    begin = now - minutes * 60
    with sqlite3.connect(database.as_uri() + '?mode=ro', uri=True, timeout=1) as db:
        db.execute('PRAGMA query_only=ON')
        data = db.execute(
            'SELECT ts, power_source, battery_percent, battery_flow_w FROM samples '
            'WHERE ts BETWEEN ? AND ? ORDER BY ts',
            (begin, now),
        ).fetchall()
    valid = [
        (ts, ac, pct, watts)
        for ts, ac, pct, watts in data
        if type(ts) in (float, int)
        and begin <= ts <= now
        and ac in ('AC Power', 'Battery Power')
        and isinstance(pct, (int, float))
        and 0 <= pct <= 100
        and isinstance(watts, (int, float))
        and -300 <= watts <= 300
    ]
    times = [begin, *(row[0] for row in valid), now]
    gaps = [b - a for a, b in zip(times, times[1:])]
    result = dict(
        minutes=minutes,
        samples=len(valid),
        invalid=len(data) - len(valid),
        gaps_over_45s=sum(g > 45 for g in gaps),
        largest_gap_seconds=round(max(gaps), 1),
    )
    if valid:
        low = min(valid, key=lambda row: row[2])
        result.update(
            first_ts=valid[0][0],
            last_ts=valid[-1][0],
            first_percent=valid[0][2],
            last_percent=valid[-1][2],
            minimum_percent=low[2],
            minimum_ts=low[0],
            maximum_percent=max(row[2] for row in valid),
            on_ac=sum(row[1] == 'AC Power' for row in valid),
            draining_on_ac=sum(row[1] == 'AC Power' and row[3] < -5 for row in valid),
        )
        # Integrate only observed intervals. No interpolation across an unplug,
        # a missing observation, duplicate timestamp or discontinuity.
        if (
            len(valid) >= 2
            and result['invalid'] == result['gaps_over_45s'] == 0
            and result['on_ac'] == len(valid)
            and min(gaps[1:-1]) > 0
        ):
            span = valid[-1][0] - valid[0][0]
            watt_seconds = math.fsum((b[0] - a[0]) * (a[3] + b[3]) / 2 for a, b in zip(valid, valid[1:]))
            result['ac_trend'] = dict(
                observed_seconds=round(span, 1),
                delta_points=valid[-1][2] - valid[0][2],
                mean_battery_w=round(watt_seconds / span, 2),
                net_battery_wh=round(watt_seconds / 3600, 3),
            )
    return result


def resources(now, database):
    with sqlite3.connect(database.as_uri() + '?mode=ro', uri=True, timeout=1) as db:
        db.execute('PRAGMA query_only=ON')
        data = db.execute(
            'SELECT ts,power_source,thermal_state,cpu_idle,gpu_device,swapouts FROM samples WHERE ts>=? ORDER BY ts',
            (now - 120,),
        ).fetchall()
    if not data or type(data[-1][0]) not in (int, float) or not -5 <= now - data[-1][0] <= 90:
        return {}, ['missing_or_stale_powerwatch']
    latest = data[-1]
    if not all(isinstance(value, str) for value in latest[1:3]):
        return {}, ['invalid_powerwatch']
    result = dict(
        age_seconds=round(now - latest[0], 1), power=latest[1], thermal=latest[2], samples=len(data)
    )
    alerts = []
    if latest[1] != 'AC Power':
        alerts.append('battery_power')
    if latest[2] in ('serious', 'critical'):
        alerts.append('thermal_pressure')
    if any(b[0] - a[0] > 45 for a, b in zip(data, data[1:])):
        alerts.append('sampling_gap')
    swap = [r[5] for r in data]
    if (
        len(swap) >= 2
        and all(type(v) in (float, int) and 0 <= v < 2**64 for v in swap)
        and all(b >= a for a, b in zip(swap, swap[1:]))
    ):
        result['swapouts_raw_delta'] = swap[-1] - swap[0]
        if result['swapouts_raw_delta'] > 0:
            alerts.append('swapouts_observed')
    else:
        result['swapouts_raw_delta'] = None
    for i, metric in [(3, 'cpu'), (4, 'gpu')]:
        values = [r[i] for r in data if type(r[i]) in (float, int) and 0 <= r[i] <= 100]
        if len(values) != sum(r[i] is not None for r in data):
            alerts.append(f'invalid_{metric}_readings')
        if values:
            mean = sum(values) / len(values)
            result[metric + '_mean_percent'] = round(100 - mean if metric == 'cpu' else mean, 2)
    return result, alerts


def rate(progress, history):
    """Compare step rates only within a single phase of a single run."""
    if not history:
        return {}, []
    last = history[-1]
    delta = progress['elapsed'] - last['elapsed']
    steps = progress['step'] - last['step']
    if delta <= 0 or steps <= 0:
        return {}, []
    values = dict(
        steps_per_second=round(steps / delta, 4),
    )
    if 'tokens' in progress and 'tokens' in last:
        values['tokens_per_second'] = round((progress['tokens'] - last['tokens']) / delta, 2)
    if 'targets' in progress and 'targets' in last:
        values['targets_per_second'] = round((progress['targets'] - last['targets']) / delta, 2)
    reference = [h['steps_per_second'] for h in history if h.get('steps_per_second') and h['step'] >= 100]
    alerts = []
    if len(reference) >= 3:
        typical = median(reference)
        values['median_steps_per_second'] = typical
        if steps / delta < 0.8 * typical:
            alerts.append('step_rate_down_over_20_percent')
    return values, alerts


def update_windows(run, state, plans):
    """Measure four adjacent blocks even on a fit shorter than four clock samples."""
    spec = plans.get('fastcycle.study_' + str(state.get('phase')))
    arm = state.get('training_tags', {}).get('arm')
    step = state.get('progress', {}).get('step')
    age = state.get('heartbeat_age_seconds')
    if not spec or arm not in spec[0] or type(step) is not int or age is None or not 0 <= age <= 180:
        return None
    local = step - spec[0].index(arm) * spec[1]
    width = (
        50
        if state['phase']
        in ('acquisition', 'binding', 'readout', 'authors', 'scale', 'weighting', 'neighbors', 'position')
        else 100
    )
    if not 5 * width <= local <= spec[1]:
        return None
    path = run / arm / 'steps.jsonl'
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        return None
    try:
        # Never scan the journal, retain row content or follow a label from a log.
        with path.open('rb') as f:
            start = max(0, f.seek(0, os.SEEK_END) - 262144)
            f.seek(start)
            lines = f.read(262144).split(b'\n')[int(start > 0) : -1]
        seconds = []
        for line in reversed(lines):
            row = json.loads(line)
            if type(row.get('step')) is not int:
                return None
            if row['step'] > local:
                continue
            t = row['seconds']
            if (
                row['step'] != local - len(seconds)
                or type(t) not in (int, float)
                or not 0 < t <= 1e9
                or (seconds and t >= seconds[-1])
            ):
                return None
            seconds.append(t)
            if len(seconds) == 4 * width + 1:
                break
        if len(seconds) < 4 * width + 1:
            return None
        rates = [width / (seconds[i] - seconds[i + width]) for i in range(0, 4 * width, width)]
        if not all(0 < r < 1e9 for r in rates):
            return None
        typical = median(rates[1:])
        return dict(
            fit_step=local,
            steps_per_second=round(rates[0], 4),
            prior_median=round(typical, 4),
            slowdown=rates[0] < 0.8 * typical,
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
        return None


def matching_sample(current, previous):
    if not current.get('active') or not previous.get('active'):
        return False
    if any(
        current.get(k) != previous.get(k)
        for k in ('run', 'phase', 'worker', 'power_mode', 'training_tags', 'evaluation_tags')
    ):
        return False
    for key in ('training_tags', 'evaluation_tags'):
        if 'unknown' in current.get(key, {}).values():
            return False
    return current.get('progress', {}).get('total') == previous.get('progress', {}).get('total')


def cpu_resume_blockers(row):
    """Explain a recorded CPU rest using current telemetry. Only the worker decides."""
    if row.get('reason') or not all(
        k in row
        for k in (
            'ac',
            'normal',
            'thermal',
            'continuous',
            'samples',
            'seconds',
            'flow_w',
            'delta_points',
            'percent',
        )
    ):
        return ['missing_telemetry']
    reasons = []
    if not row['ac']:
        reasons.append('mains_unstable')
    if not row['continuous'] or row['seconds'] < 180 or row['samples'] < 4:
        reasons.append('insufficient_coverage')
    if not row['normal'] or row['thermal'] != 'normal':
        reasons.append('thermal_recovery')
    if row['percent'] < 35:
        reasons.append('charge_below_35')
    if row['delta_points'] < 0:
        reasons.append('charge_falling')
    if row['flow_w'] < -2:
        reasons.append('discharge_over_2w')
    return reasons


def shared_probe(state, current, trace):
    """Count completed answers and estimate time over at least two direct-check periods."""
    phase = current.get('phase')
    heads = {'scale': 24, 'weighting': 48, 'neighbors': 24}.get(phase)
    tag = 'all'
    planned = done = heads
    if phase == 'position':
        tag = current.get('evaluation_tags', {}).get('arm')
        if tag not in ('authors', 'neighbors'):
            return None
        heads = 16
        planned = 32
        done = 16 if tag == 'authors' else 32
    age = state.get('heartbeat_age_seconds')
    budget = state.get('budget_seconds_remaining_now')

    def point(sample):
        p = sample.get('progress', {})
        stamp = sample.get('sample_time')
        n = p.get('completed')
        if (
            p.get('total') == 1152
            and type(n) is int
            and 0 <= n <= 1152
            and n % 8 == 0
            and type(stamp) in (float, int)
            and math.isfinite(stamp)
            and 'battery_rest_age_seconds' not in sample
        ):
            return n, stamp

    last = point(current)
    if not (
        last
        and heads
        and current.get('active')
        and current.get('worker') == phase
        and current.get('evaluation_tags') == dict(arm=tag, stage='probe')
        and state.get('training_counts') == dict(planned=planned, completed=done)
        and type(age) in (float, int)
        and 0 <= age <= 180
        and 'battery_rest_age_seconds' not in state
    ):
        return None
    n, stamp = last
    summary = dict(
        heads=heads,
        answers_completed=n * heads,
        answers_planned=1152 * heads,
        direct_checks_completed=((n + 95) // 96) * 8 * heads,
    )
    if phase == 'position':
        summary['cohort'] = tag
    if n == 1152 or type(budget) is not int or budget < 0:
        return summary
    prev = last
    for sample in reversed(trace):
        if not matching_sample(current, sample) or not (earlier := point(sample)):
            break
        if earlier == prev:
            continue
        if not (0 < prev[1] - earlier[1] <= 180 and earlier[0] < prev[0]):
            break
        prev = earlier
        count = n - earlier[0]
        if count >= 192:
            seconds = stamp - earlier[1]
            remaining = math.ceil(seconds * (1152 - n) / count)
            summary.update(
                sampled_prompts=count,
                answers_per_second=round(heads * count / seconds, 2),
                estimated_remaining_seconds=remaining,
                estimated_spare_seconds=budget - remaining,
            )
            break
    if tag == 'authors' and 'estimated_remaining_seconds' in summary:
        summary['estimated_cohort_seconds'] = summary.pop('estimated_remaining_seconds')
        summary.pop('estimated_spare_seconds')
    return summary


def projection(state, progress, history):
    """Estimate time for updates only. Never change deadlines or launch work."""
    total = state.get('planned_updates')
    steps = progress.get('step')
    remaining = state.get('budget_seconds_remaining_now')
    age = state.get('heartbeat_age_seconds')
    if not (
        type(total) is int
        and type(steps) is int
        and 0 < steps < total
        and type(remaining) is int
        and age is not None
        and 0 <= age <= 180
    ):
        return None
    recent = [r['steps_per_second'] for r in history[-5:] if r.get('steps_per_second', 0) > 0]
    if len(recent) < 3:
        return None
    seconds = math.ceil((total - steps) / median(recent))
    return dict(
        planned_updates=total,
        remaining_updates=total - steps,
        estimated_update_seconds=seconds,
        estimated_spare_seconds=remaining - seconds,
    )


def fit_projection(run, state, order, now):
    """Use completion times of whole adapter fits, excluding the initial parent evaluation."""
    counts = state.get('training_counts', {})
    done = counts.get('completed')
    budget = state.get('budget_seconds_remaining_now')
    age = state.get('heartbeat_age_seconds')
    if not (
        state.get('phase') == 'binding'
        and counts.get('planned') == len(order)
        and type(done) is int
        and 2 <= done < len(order)
        and type(budget) is int
        and budget >= 0
        and age is not None
        and 0 <= age <= 180
        and 'battery_rest_age_seconds' not in state
    ):
        return None
    stamps = []
    try:
        # Fixed names from the reader. Never open private answer journals.
        for name in ('start', *order[:done]):
            path = run / name / 'development.jsonl'
            if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
                return None
            stamps.append(path.stat().st_mtime)
    except OSError:
        return None
    durations = [b - a for a, b in zip(stamps, stamps[1:])]
    if min(durations) <= 0 or stamps[-1] > now or max(durations) > 10800:
        return None
    typical = median(durations)
    # Once the current fit runs longer than expected, keep subsequent fits in the estimate.
    remaining = max(0, typical - (now - stamps[-1])) + (len(order) - done - 1) * typical
    return dict(
        completed_fits=done,
        median_fit_seconds=round(typical, 1),
        estimated_remaining_seconds=round(remaining),
        estimated_spare_seconds=round(budget - remaining),
    )


def track_rates(tracks, previous):
    """Use synchronized training seconds for throughput. Pacing and evaluation are excluded."""
    active = sum(row['seconds'] for row in tracks.values())
    result = {}
    warnings = []
    for name, row in tracks.items():
        seconds = row['seconds']
        out = dict(row, share_percent=round(100 * seconds / active, 2) if active else None)
        result[name] = out
        before = previous.get(name)
        if not before:
            continue
        if any(row[k] < before[k] for k in ('tokens', 'saved', 'step', 'seconds')):
            warnings.append(name + '_progress_regressed')
            continue
        delta = seconds - before['seconds']
        if delta > 0 and row['step'] > before['step']:
            out['active_tokens_per_second'] = round((row['tokens'] - before['tokens']) / delta, 2)
    if active >= 120 and max(t['share_percent'] for t in result.values()) > 52:
        warnings.append('uneven_training_time')
    return result, warnings


def snapshot(project, status, previous, now, database):
    errors = []
    run, choices = status.discover(project, errors, now)
    result = dict(at=status.iso(now), active=False, warnings=[], battery=battery_status(now, database))
    try:
        trend = battery_window(now, database, 15).get('ac_trend')
        if trend:
            result['ac_trend_15m'] = trend
    except (OSError, sqlite3.Error):
        pass  # The live battery reader reports missing telemetry independently.
    if run is None:
        if choices:
            result['warnings'].append('multiple_active_runs')
    else:
        state = status.summarize(run, now, errors)
        result.update(
            run=str(run.relative_to(project / 'runs')), status=state.get('status'), phase=state.get('phase')
        )
        if state.get('status') in status.ACTIVE:
            result.update(
                active=True, warnings=state['warnings'], heartbeat_age_seconds=state['heartbeat_age_seconds']
            )
            result['power_mode'] = power_mode()
            remaining = state.get('budget_seconds_remaining_now')
            if type(remaining) is int and remaining >= 0:
                result['budget_seconds_remaining_now'] = remaining
            if state.get('reserve_policy') == 'cpu':
                result['reserve_policy'] = 'cpu'
            fits = fit_projection(run, state, getattr(status, 'BINDING_ORDER', ()), now)
            if fits:
                result['fit_projection'] = fits
                if fits['estimated_spare_seconds'] < 60:
                    result['warnings'].append('evaluation_deadline_at_risk')
            if (
                previous.get('active')
                and previous.get('power_mode') is not None
                and result['power_mode'] is not None
                and result['power_mode'] != previous.get('power_mode')
            ):
                result['warnings'].append('power_mode_changed')
            progress = state.get('progress') or {}
            if not isinstance(progress, dict):
                progress = {}
            progress = {
                k: v
                for k, v in progress.items()
                if k in ('step', 'elapsed', 'tokens', 'targets', 'completed', 'total')
                and type(v) in (float, int)
                and 0 <= v < 1e20
                and math.isfinite(v)
            }
            if 'battery_rest_age_seconds' in state:
                result['battery_rest_age_seconds'] = state['battery_rest_age_seconds']
                result['last_progress_before_rest'] = progress
                if result.get('budget_seconds_remaining_now', 61) <= 60:
                    result['warnings'].append('battery_rest_near_deadline')
                if result.get('reserve_policy') == 'cpu':
                    result['cpu_resume_blockers'] = cpu_resume_blockers(result['battery'])
                progress = {}  # Never include an intentional wait in the next throughput estimate.
            result['progress'] = progress
            if state.get('tracks') and result['phase'] == 'tandem':
                same = all(result[k] == previous.get(k) for k in ('run', 'phase', 'power_mode'))
                result['tracks'], warnings = track_rates(
                    state['tracks'], previous.get('tracks', {}) if same else {}
                )
                result['warnings'].extend(warnings)
            if all(k in progress for k in ('step', 'elapsed')):
                same = all(result[k] == previous.get(k) for k in ('run', 'phase', 'power_mode'))
                tags = state.get('training_tags', {})
                if tags:
                    result['training_tags'] = tags
                same = same and tags == previous.get('training_tags', {}) and 'unknown' not in tags.values()
                history = previous.get('history', []) if same else []
                if history and any(
                    progress[k] < history[-1][k]
                    for k in ('step', 'elapsed', 'tokens', 'targets')
                    if k in progress and k in history[-1]
                ):
                    history = []
                    result['warnings'].append('progress_regressed')
                rates, warnings = rate(progress, history)
                if not history or progress['step'] > history[-1]['step']:
                    history = [*history, dict(**progress, **rates)][-120:]
                result.update(history=history, rates=rates)
                result['warnings'].extend(warnings)
                window = update_windows(run, state, getattr(status, 'FIT_PLANS', {}))
                if window:
                    result['update_window'] = window
                    if window['slowdown']:
                        width = (
                            50
                            if state['phase']
                            in (
                                'acquisition',
                                'binding',
                                'readout',
                                'authors',
                                'scale',
                                'weighting',
                                'neighbors',
                                'position',
                            )
                            else 100
                        )
                        result['warnings'].append(f'last_{width}_updates_down_over_20_percent')
                estimate = projection(state, progress, history)
                if estimate:
                    result['projection'] = estimate
                    if estimate['estimated_spare_seconds'] < 60:
                        result['warnings'].append('training_deadline_at_risk')
            elif 'completed' in progress and state['heartbeat_age_seconds'] is not None:
                stamp = now - state['heartbeat_age_seconds']
                result['sample_time'] = stamp
                last = previous.get('progress', {})
                tags = state.get('evaluation_tags', {})
                if tags:
                    result['evaluation_tags'] = tags
                if (
                    previous.get('run') == result['run']
                    and previous.get('phase') == result['phase']
                    and previous.get('worker') == state['progress'].get('phase')
                    and previous.get('power_mode') == result['power_mode']
                    and previous.get('evaluation_tags', {}) == tags
                    and 'unknown' not in tags.values()
                    and progress.get('total') == last.get('total')
                    and 'sample_time' in previous
                    and 'completed' in last
                ):
                    delta = stamp - previous['sample_time']
                    items = progress['completed'] - last['completed']
                    if items < 0:
                        result['warnings'].append('progress_regressed')
                    elif 0 < delta <= 180 and items > 0 and 0 <= state['heartbeat_age_seconds'] <= 180:
                        result['rates'] = dict(items_per_second=round(items / delta, 3))
                result['worker'] = state['progress'].get('phase')
                summary = shared_probe(state, result, previous.get('trace', []))
                if summary:
                    result['shared_probe'] = summary
                    if summary.get('estimated_spare_seconds', 60) < 60:
                        result['warnings'].append('evaluation_deadline_at_risk')
            try:
                conditions, warnings = resources(now, database)
                result['system'] = conditions
                result['warnings'].extend(warnings)
            except (OSError, sqlite3.Error):
                result['warnings'].append('powerwatch_unavailable')
    if result['battery'].get('draining_on_ac'):
        result['warnings'].append('battery_draining_on_ac')
    trend = result.get('ac_trend_15m')
    if trend and trend['delta_points'] <= -2 and trend['mean_battery_w'] < 0:
        result['warnings'].append('sustained_charge_loss_on_ac')
    if result.get('reserve_policy') == 'cpu':
        percent = result['battery'].get('percent')
        if percent is not None and percent <= 25:
            result['warnings'].append('cpu_battery_at_or_below_floor')
        elif percent is not None and percent <= 30:
            result['warnings'].append('cpu_battery_rest')
    elif 'battery_at_or_below_floor' in result['battery'].get('blockers', []):
        result['warnings'].append('battery_at_or_below_floor')
    if result['battery'].get('reason'):
        result['warnings'].append(result['battery']['reason'])
    if errors:
        result['warnings'].append('unreadable_status')
    # Keep a rolling trace across phase transitions without retaining any answers.
    trace = previous.get('trace', [])
    if result['active'] or result['warnings'] or previous.get('active'):
        trace = [*trace, {k: v for k, v in result.items() if k != 'history'}][-120:]
    result['trace'] = trace
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--reader', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--save', action='store_true')
    mode.add_argument('--battery-minutes', type=int, help='Show battery history for 1 to 1440 minutes')
    args = parser.parse_args()
    if args.battery_minutes is not None and not 1 <= args.battery_minutes <= 1440:
        parser.error('Expected 1 to 1440 minutes')
    root = args.project.resolve()
    module = reader(args.reader or root / '.agents/skills/read-training-status/scripts/status.py')
    output = root / 'runs/system-resources/cycle-health.json'
    previous = module.read_json(output, []) or {}
    if not isinstance(previous, dict):
        previous = {}
    db = Path.home() / 'Library/Application Support/PowerWatch/data/powerwatch.sqlite3'
    now = time.time()
    result = snapshot(root, module, previous, now, db)
    if args.battery_minutes:
        try:
            window = battery_window(now, db, args.battery_minutes)
            for key in ('first_ts', 'last_ts', 'minimum_ts'):
                if key in window:
                    window[key] = module.iso(window[key])
            result['battery_window'] = window
        except (OSError, sqlite3.Error):
            result['warnings'].append('battery_history_unavailable')
    if args.save:
        output.parent.mkdir(exist_ok=True, parents=True)
        fd, tmp = tempfile.mkstemp(dir=output.parent)
        try:
            with os.fdopen(fd, 'w') as stream:
                json.dump(result, stream, allow_nan=False)
            os.replace(tmp, output)
        finally:
            Path(tmp).unlink(missing_ok=True)
    else:
        result.pop('history', None)
        result.pop('trace', None)
        result['last_check'] = previous.get('at')
        checked = module.timestamp(result['last_check'])
        if checked is None or time.time() - checked > 180:
            result['warnings'].append('missing_or_stale_scheduled_check')
        result['recent_alerts'] = [r for r in previous.get('trace', []) if r.get('warnings')][-3:]
        if checked is not None and 0 <= time.time() - checked <= 180 and matching_sample(result, previous):
            result['last_sampled_rates'] = previous.get('rates', {})
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
