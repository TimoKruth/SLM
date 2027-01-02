"""Validate the public capacity ledger, decision rules and paired empty-stem controls."""

import json
import re
from datetime import datetime
from pathlib import Path

from tools.choice_capacity import preflight
from tools.experiment_log import require
from tools.tandem_evidence import check_stage

ROOT = Path(__file__).resolve().parents[1] / 'reports/retention-2027-01-02'
PRIOR = ROOT.parent / 'passage-2027-01-02'


def check_interruption(receipt, result, parent):
    start, end, deadline = [datetime.fromisoformat(result[k]) for k in ('started', 'finished', 'deadline')]
    recipe = receipt['recipe']
    tracks = result['tracks']
    require(
        result['plan_sha256'] == receipt['plan_sha256']
        and result['status'] == 'interrupted'
        and result['reason'] == 'Fresh AC PowerWatch sample required'
        and start < end < deadline
        and (deadline - start).total_seconds() == recipe['seconds'] == 7200
        and abs((end - start).total_seconds() - result['seconds']) <= 0.0011,
        'Invalid stop',
    )
    require(
        result['graded'] == 0
        and result['retired'] == receipt['coverage']['items'] == 224
        and not {'advance', 'teacher', 'scores', 'losses', 'locked'}.intersection(result),
        'Partial decision',
    )
    r = result['resources']
    require(
        r['samples'] == r['normal'] == r['mains'] > 0
        and r['max_gap_seconds'] > 90
        and result['battery']['last_sample_age_seconds'] > 90,
        'Missing telemetry gap',
    )
    require(recipe['active_seconds'] == 1850 and recipe['horizons'] == [600, 1200], 'Wrong horizons')
    check_progress(recipe, result, parent, tolerance=0.1)
    for name, t in tracks.items():
        offset = parent['cumulative_step'] if name == '351m' else 0
        base = parent['cumulative_tokens'] if name == '351m' else 0
        probe = t['blind']
        first, last = t['saved']
        require(
            probe['plan'] == result['plan_sha256']
            and re.fullmatch('[a-f0-9]{64}', probe['sha256'])
            and offset < first['step'] < probe['step'] <= last['step'] < t['cumulative_step']
            and 0 < first['seconds'] < 600 <= probe['seconds'] <= last['seconds'] < t['seconds'] < 1200
            and base < first['tokens'] < last['tokens'] < t['cumulative_tokens'],
            'Wrong interrupted chronology',
        )


def check_progress(recipe, result, parent, *, tolerance):
    tracks = result['tracks']
    require(
        set(tracks) == {'98m', '351m'}
        and sum(t['step'] for t in tracks.values()) == result['steps']
        and sum(t['tokens'] for t in tracks.values()) == result['tokens']
        and 0 < result['monitor_last_event'] <= result['monitor_steps'] <= result['steps']
        and re.fullmatch('[a-f0-9]{64}', result['ledger']),
        'Invalid journal',
    )
    total = sum(t['seconds'] for t in tracks.values())
    require(
        0 < total <= result['seconds'],
        'Bad time allocation',
    )
    for name, t in tracks.items():
        offset = parent['cumulative_step'] if name == '351m' else 0
        base = parent['cumulative_tokens'] if name == '351m' else 0
        period = recipe['tracks'][name]['period']
        require(
            t['step'] == sum(t['updates'].values()) == t['cumulative_step'] - offset
            and t['updates']['choice'] == t['cumulative_step'] // period - offset // period
            and sum(t['source_tokens'].values())
            == t['tokens']
            == sum(t['by_task'].values())
            == t['cumulative_tokens'] - base
            and t['share_percent'] == round(100 * t['seconds'] / total, 4)
            and abs(t['share_percent'] - 50) < tolerance,
            'Wrong exposure',
        )
        for c in t['saved']:
            require(
                set(c['hashes']) == {'model.safetensors', 'optimizer.npz', 'state.json', 'model_config.json'}
                and all(re.fullmatch('[a-f0-9]{64}', h) for h in c['hashes'].values()),
                'Incomplete save',
            )


def check(receipt, result, prior):
    parent = prior['tracks']['351m']
    recipe = receipt['recipe']
    coverage = receipt['coverage']
    require(
        prior['plan_sha256'] == recipe['parent_plan']
        and prior['advance']['351m']
        and recipe['parent_step'] == parent['cumulative_step'] == 6778
        and recipe['parent_tokens'] == parent['cumulative_tokens'] == 11284788,
        'Invalid prior endpoint',
    )
    preflight(coverage['capacity'], quota=96, minimum=224, min_sources=4)
    require(
        coverage['choice_dev'] == recipe['quotas'] == dict(aqua_rat=96, logiqa=24, medqa=24, race=80)
        and all(coverage['capacity'][s]['upper'] >= n for s, n in coverage['choice_dev'].items()),
        'Impossible panel',
    )
    options = coverage['option_counts']
    require(options == {'4': 128, '5': 96}, 'Unexpected choice inventory')
    if result.get('status') == 'interrupted':
        return check_interruption(receipt, result, parent)
    check_stage(receipt, result, window=7200, target=1850, options=options, parents={'351m': parent})
    require(
        recipe['teacher_correct'] == 0.75
        and recipe['teacher_wrong'] == 0.25
        and result['teacher']
        == dict(
            plan=receipt['plan_sha256'],
            weights=recipe['tracks']['98m']['initial'],
            updates=result['tracks']['98m']['updates']['choice'],
        ),
        'Teacher verification drift',
    )
    require(recipe['horizons'] == [600, 1200], 'Unexpected horizons')
    for name in ('98m', '351m'):
        curve = result['scores'][name]['curve']
        snapshots = result['horizons'][name]
        track = result['tracks'][name]
        require(set(curve) == set(snapshots) == {'600', '1200'}, 'Missing snapshot')
        last_step = track['cumulative_step'] - track['step']
        for t in recipe['horizons']:
            item = snapshots[str(t)]
            hits = curve[str(t)]
            require(
                item['plan'] == result['plan_sha256']
                and last_step < item['step'] < track['cumulative_step']
                and t <= item['seconds'] < t + 600
                and type(hits) is int
                and 0 <= hits <= coverage['items']
                and len(item['sha256']) == 64,
                'Unverifiable snapshot',
            )
            last_step = item['step']
    losses = result['losses']
    minimum = sum(n / int(k) for k, n in options.items()) / coverage['items']
    for name, key in [('351m', '351m-end'), ('98m', '98m-start')]:
        require(abs(losses[name + '-start'] - prior['losses'][key]) <= 1e-5, 'Wrong initial loss')
        for s, d in prior['diagnostics'][key].items():
            require(
                result['diagnostics'][name + '-start'][s]['answer_tokens'] == d['answer_tokens'],
                'Wrong diagnostic cohort',
            )
        scores = result['scores'][name]
        for when, col in [('start', 'baseline'), ('end', 'candidate')]:
            blank = scores['empty'][when]
            require(
                type(blank['correct']) is int
                and 0 <= blank['correct'] <= coverage['items']
                and blank['correct'] + blank['full_minus_empty'] == scores['paired'][col]
                and minimum - 1e-10 <= blank['confidence'] <= 1,
                'Invalid empty control',
            )
    expected = {
        '98m': result['scores']['98m']['paired']['interval_pp'][0] > 0
        and losses['98m-end'] <= 1.02 * losses['98m-start'],
        '351m': losses['351m-end'] <= 0.98 * losses['351m-start'],
    }
    require(result['advance'] == expected, 'Inconsistent decision')


if __name__ == '__main__':
    check(
        json.loads((ROOT / 'preparation.json').read_bytes()),
        json.loads((ROOT / 'aggregate.json').read_bytes()),
        json.loads((PRIOR / 'aggregate.json').read_bytes()),
    )
    print('Retention interruption, counts and saved progress verified')
