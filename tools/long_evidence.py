"""Verify the paired training report or replay preparation and scoring without loading a model."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from benchmark_eval.storage import sha
from fastcycle import gap, long_data, long_panel
from fastcycle.study_long import ARMS, RECIPE, REPORTS, TRAIN, TRAIN_HASH, advantage, parameters, parent
from slm.artifacts import load_tokenizer

from .overnight_evidence import ROOT, check_groups, check_pairs, require

PLAN = '1c640aba09c38526a6e257355240d4eefbb7151eeb97b7455afcd63f306ae06f'
RUN = ROOT / 'runs/long197-2026-12-30'
PROBES = {'600': 128, '1200': 128, '1800': 1021}


def check_contrasts(report, count):
    metrics = report['metrics']
    names = {'start', *ARMS}
    require(set(metrics) == names, 'Incomplete arms')
    expected = {f'{name}_vs_start' for name in ARMS} | {'large1_vs_small1', 'large2_vs_small2'}
    require(set(report['paired']) == expected, 'Missing matched comparison')
    for name, pair in report['paired'].items():
        new, base = name.split('_vs_')
        a, b = metrics[base]['correct'], metrics[new]['correct']
        check_pairs(pair, count, a, b)
        lo, hi = pair['interval_pp']
        require(
            pair['tasks'] == count
            and pair['baseline'] == a
            and pair['candidate'] == b
            and pair['delta_pp'] == round(100 * (b - a) / count, 3)
            and -100 <= lo <= hi <= 100,
            'Invalid paired estimate',
        )


def check(data):
    require(data['plan_sha256'] == PLAN and 0 < data['seconds'] <= RECIPE['seconds'], 'Wrong plan or budget')
    dev, external = data['development'], data['external']
    draw = data['coverage']['external']
    n = draw['items']
    require(
        n == len(long_panel.SUBJECTS) * long_panel.QUOTA
        and draw['source_sha256'] == long_panel.DIGEST
        and draw['subjects'] == list(long_panel.SUBJECTS)
        and draw['per_subject'] == long_panel.QUOTA,
        'Invalid transfer draw',
    )
    check_contrasts(dev, 1021)
    check_contrasts(external, n)
    require(dev['metrics']['start']['correct'] == 434, 'Changed development control')
    for row in dev['metrics'].values():
        check_groups(row, 1021, ['by_family', 'by_route'])
        require(
            {k: v['tasks'] for k, v in row['by_route'].items()} == dict(option=723, span=141, causal=157),
            'Route coverage drift',
        )
    for row in external['metrics'].values():
        check_groups(row, n, ['by_subject'])
        require(
            {k: v['tasks'] for k, v in row['by_subject'].items()}
            == {k: long_panel.QUOTA for k in long_panel.SUBJECTS},
            'Unequal subject counts',
        )
    journals = external['journals']['arms']
    require(set(journals) == {'start', *ARMS} and journals['start']['weights'] == gap.BASE, 'Wrong baseline')
    require(set(data['training']) == set(ARMS), 'Incomplete training')
    for name, (seed, layers) in ARMS.items():
        fit = data['training'][name]
        row = dev['metrics'][name]
        require(
            fit['parameters'] == parameters(layers)
            and fit['weights'] == journals[name]['weights']
            and 0 < fit['train_seconds'] < data['seconds']
            and fit['peak_mib'] > 0,
            'Wrong endpoint',
        )
        for step, count in PROBES.items():
            require(fit[step]['count'] == count and 0 <= row['probes'][step] <= 128, 'Incomplete probe')
        exposure = data['coverage']['training'][str(seed)]
        tr = row['training']
        counts = tr['by_objective']
        require(
            {k: v['steps'] for k, v in counts.items()} == dict(option=1260, span=270, language=270),
            'Changed objective schedule',
        )
        for field in ('tokens', 'targets'):
            require(sum(r[field] for r in counts.values()) == tr[field], 'Counter drift')
        for task, record in counts.items():
            info = exposure[task]
            require(
                info['draws'] == sum(info['sources'].values()) == record['examples']
                and 0 < info['unique_prompts'] <= info['draws']
                and 0 < info['groups'] <= info['draws'],
                'Training exposure drift',
            )
    for i in (1, 2):
        a, b = [dev['metrics'][f'{s}{i}']['training'] for s in ('large', 'small')]
        require(a['by_objective'] == b['by_objective'], 'Unmatched batches')
    require(data['size_advantage'] is advantage(dev, external), 'Decision mismatch')


def check_choices(data, choices):
    rows = data['development']['metrics']
    require(set(choices['models']) == set(ARMS), 'Missing choice diagnostics')
    for name, item in choices['models'].items():
        for task, steps in rows[name]['training']['by_objective'].items():
            norms = choices['gradients'][name][task]
            require(
                0 <= norms['above_one'] <= norms['steps'] == steps['steps'] and norms['median'] >= 0,
                'Invalid gradient totals',
            )
        total = item['total']
        require(
            total['tasks'] == 723
            and total['correct'] == rows[name]['by_route']['option']['correct']
            and total['correct']
            == rows['start']['by_route']['option']['correct'] + total['wins'] - total['losses']
            and 0 <= total['wins'] + total['losses'] <= total['changed'] <= 723,
            'Invalid choice changes',
        )
        for field in ('by_source', 'by_kind'):
            require(
                all(sum(row[k] for row in item[field].values()) == value for k, value in total.items()),
                'Inconsistent choice breakdown',
            )
    for group, names in [
        ('large', ['large1', 'large2']),
        ('small', ['small1', 'small2']),
        ('all', list(ARMS)),
    ]:
        common = choices['agreement'][group]
        require(0 <= common['same_answer'] <= 723, 'Invalid agreement')
        for field in ('wins', 'losses'):
            key = 'common_gains' if field == 'wins' else 'common_losses'
            require(
                0 <= common[key] <= min(choices['models'][m]['total'][field] for m in names),
                'Inconsistent overlap',
            )


def replay_training_inputs():
    manifest = TRAIN / 'manifest.json'
    require(sha(manifest) == TRAIN_HASH, 'Training manifest changed')
    record = json.loads(manifest.read_bytes())
    require(sha(long_data.__file__) == record['sampler'], 'Training sampler changed')
    pool = long_data.pools(load_tokenizer(parent()))
    with tempfile.TemporaryDirectory(dir=ROOT / 'runs') as tmp:
        folder = Path(tmp)
        for key, digest in record['batches'].items():
            seed = int(key)
            info = long_data.build(folder, pool, seed, RECIPE['updates'])
            require(
                info == record['coverage'][key]
                and sha(folder / f'{seed}.npz') == digest == sha(TRAIN / f'{seed}.npz'),
                'Cannot reconstruct saved batches',
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    raw = (REPORTS / 'aggregate.json').read_bytes()
    data = json.loads(raw)
    choices = (REPORTS / 'choices.json').read_bytes()
    check(data)
    check_choices(data, json.loads(choices))
    print('Training and evaluation counts are consistent', flush=True)
    if args.replay:
        replay_training_inputs()
        print('Both training schedules reproduced', flush=True)
        cmd = [
            sys.executable,
            '-m',
            'fastcycle.supervised',
            'audit',
            '--study',
            'study_long',
            '--run',
            str(RUN),
            '--plan-sha256',
            PLAN,
        ]
        require(subprocess.check_output(cmd, cwd=ROOT, timeout=420) == raw, 'Private audit mismatch')
        cmd = [sys.executable, '-m', 'tools.long_choices']
        require(subprocess.check_output(cmd, cwd=ROOT, timeout=60) == choices, 'Choice diagnostic mismatch')
        print('All endpoints and comparisons reproduced', flush=True)


if __name__ == '__main__':
    main()
