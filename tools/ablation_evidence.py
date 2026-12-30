"""Verify the development report, optionally replaying existing local journals without inference."""

import argparse
import json
import subprocess
import sys

from benchmark_eval.storage import sha
from fastcycle import study_ablation as study
from tools.overnight_evidence import check_groups, check_pairs, require

PLAN = '0d4da31e472986045d7a0bbc2587476760c43992d39ad131e7e60fa4681d87af'
RUN = study.ROOT / 'runs/ablation-2026-12-30'
SCHEDULES = {
    '30124001': 'f9805bb62e62f766417bd5d6ab1d41f84932f42d043ab43439313b36ac296e94',
    '30124002': '6fabc1a63eb1b34dbd7311dee003d0e1c0ae365da1d72f612823357430b64edc',
}


def check_pair(row, a, b):
    for key, n in [('overall', 1021), ('choices', 723)]:
        base, candidate = (a, b) if key == 'overall' else (a['by_route']['option'], b['by_route']['option'])
        before, after = base['correct'], candidate['correct']
        pair = row[key]
        check_pairs(pair, n, before, after)
        low, high = pair['interval_pp']
        require(
            pair['tasks'] == n
            and pair['baseline'] == before
            and pair['candidate'] == after
            and pair['delta_pp'] == round(100 * (after - before) / n, 3)
            and -100 <= low <= high <= 100,
            'Invalid paired estimate',
        )
    require(row['retained'] is study.retained(b, a), 'Retention decision mismatch')


def check_fit(name, item, metric, prior):
    require(
        item['trainable'] == study.trainable(name) and item['train_seconds'] > 0 and item['peak_mib'] > 0,
        'Invalid training cost or parameter count',
    )
    require(
        metric['inference_seconds'] > 0 and set(metric['probes']) == {'600', '1200', '1800'},
        'Incomplete evaluation',
    )
    for step, n in [('600', 128), ('1200', 128), ('1800', 1021)]:
        require(
            item[step]['count'] == n and 0 <= metric['probes'][step] <= 128, 'Incorrect evaluation counts'
        )
    tr = metric['training']
    groups = tr['by_objective']
    require(set(groups) == set(prior['by_objective']), 'Missing objective')
    for key, counts in groups.items():
        require(
            0 <= counts['clipped'] <= counts['steps']
            and {k: v for k, v in counts.items() if k != 'clipped'} == prior['by_objective'][key],
            'Schedule mismatch',
        )
    for field in ('tokens', 'targets'):
        require(tr[field] == sum(c[field] for c in groups.values()) == prior[field], 'Exposure mismatch')
    require(tr['positions_per_second'] == round(tr['tokens'] / item['train_seconds'], 2), 'Speed mismatch')


def check(data):
    require(
        data['plan_sha256'] == PLAN
        and data['coverage'] == dict(development=1021, probe=128, schedules=SCHEDULES)
        and 0 < data['phases']['ablation'] <= data['seconds'] <= study.RECIPE['seconds'],
        'Wrong campaign',
    )
    require(sha(study.EVIDENCE) == study.RECIPE['controls'], 'Prior report changed')
    prior = json.loads(study.EVIDENCE.read_bytes())['development']['metrics']
    metrics = data['metrics']
    controls = {'start': 'start', 'margin1': 'small1', 'margin2': 'small2'}
    require(
        set(metrics) == set(study.ARMS) | set(controls) and set(data['training']) == set(study.ARMS),
        'Arm inventory mismatch',
    )
    for name, row in metrics.items():
        check_groups(row, 1021, ['by_family', 'by_route'])
        require(
            {k: v['tasks'] for k, v in row['by_route'].items()} == dict(option=723, causal=157, span=141)
            and {k: v['tasks'] for k, v in row['by_family'].items()}
            == {k: v['tasks'] for k, v in prior['start']['by_family'].items()},
            'Development coverage mismatch',
        )
        require(
            all(
                0 <= v['limited'] <= v['tasks'] and 0 <= v['empty'] <= v['tasks']
                for v in row['by_route'].values()
            )
            and sum(v['cutoffs'] for v in row['by_family'].values())
            == sum(v['limited'] for v in row['by_route'].values()),
            'Invalid stop counts',
        )
        if name in controls:
            require(
                all(
                    row[k] == prior[controls[name]][k] for k in ('by_family', 'by_route', 'correct', 'tasks')
                ),
                'Control drift',
            )
        else:
            check_fit(name, data['training'][name], row, prior['small' + name[-1]]['training'])
    require(
        sum(v['train_seconds'] + metrics[k]['inference_seconds'] for k, v in data['training'].items())
        <= data['seconds'],
        'Impossible elapsed time',
    )
    pairs = data['paired']
    expected = set()
    decisions = {}
    for candidate, control in study.COMPARISONS.items():
        decisions[candidate] = True
        for seed in ('1', '2'):
            for base in (control + seed, 'start'):
                name = candidate + seed
                key = name + '_vs_' + base
                expected.add(key)
                check_pair(pairs[key], metrics[base], metrics[name])
                if base != 'start':
                    decisions[candidate] &= pairs[key]['retained']
    require(set(pairs) == expected and data['promising'] == decisions, 'Experiment decision drift')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    raw = (study.REPORTS / 'aggregate.json').read_bytes()
    check(json.loads(raw))
    print('All three comparisons and both schedules are consistent', flush=True)
    if args.replay:
        cmd = [
            sys.executable,
            '-m',
            'fastcycle.supervised',
            'audit',
            '--study',
            'study_ablation',
            '--run',
            str(RUN),
            '--plan-sha256',
            PLAN,
        ]
        require(subprocess.check_output(cmd, cwd=study.ROOT, timeout=420) == raw, 'Private audit mismatch')
        print('Reproduced training counts, frozen tensor checks and paired results')


if __name__ == '__main__':
    main()
