"""Verify the frozen selection, internal panel and matched training follow-ups."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from .learning_evidence import REPORTS, check_development, check_fit, comparable_counts
from .overnight_evidence import ROOT, check_groups, check_pairs, require

PLANS = {
    'merge': 'b81a86def5d052657e402095808dd84951b4085b3dfbd9f34350427695407297',
    'cache': 'e7120e1d8eb316f84e65a608fe9cfd841cf96cc20b221f9f421439edb33ad7d7',
    'evening': 'fbb45f15f6a19fb4a241ab4d2f9847b8f82a9133371ce09388c9617a9b14e323',
    'filter': 'a6ee45219ecd859bbd2c38e8d1524d131aeee935a5db2faf3243b93b839d83fb',
    'curriculum': '77a19f7f5b2a3d4fc73b0e1fe190c00d023f6421a6768674be01e0fde9e2e976',
}
PUBLISHED = ('merge', 'cache', 'evening', 'filter')
BUDGET = dict(merge=900, cache=1200, evening=600, filter=1000, curriculum=900)
NETWORKS = ['shared', 'raw', 'all']
POLICIES = ['dual', 'balanced', 'calibrated']
ROUTES = {'option', 'span', 'causal'}


def check_time(name, d):
    t = datetime.fromisoformat(d['finished'])
    start = datetime.fromisoformat(d['started'])
    require(
        d['plan_sha256'] == PLANS[name]
        and 0 < d['phases'][name] <= d['seconds'] <= BUDGET[name]
        and abs((t - start).total_seconds() - d['seconds']) < 0.003
        and t <= datetime.fromisoformat('2026-12-30T21:00:00+01:00'),
        'Plan or deadline drift',
    )
    watch = d['powerwatch']
    require(watch['samples'] == watch['mains'] > 0, 'Missing mains coverage')


def contrast(row, a, b):
    n = a['tasks']
    check_pairs(row, n, a['correct'], b['correct'])
    lo, hi = row['interval_pp']
    require(
        row['tasks'] == n == b['tasks']
        and row['baseline'] == a['correct']
        and row['candidate'] == b['correct']
        and -100 <= lo <= hi <= 100
        and row['delta_pp'] == round(100 * (b['correct'] - a['correct']) / n, 3),
        'Invalid paired estimate',
    )


def check_merge(d, original):
    metrics = d['metrics']
    names = {f'{a}-{b}' for a in NETWORKS for b in POLICIES}
    counts = dict(dual=1446, balanced=3740, calibrated=4616)
    require(
        set(metrics) == names
        and set(d['models']) == set(NETWORKS)
        and set(d['paired']) == names - {'shared-dual'}
        and d['coverage']
        == dict(
            choices=723, other=298, evaluations=counts, source_report=hashlib.sha256(original).hexdigest()
        ),
        'Wrong selection inventory',
    )
    control = metrics['shared-dual']
    require(
        all(control[k] == v for k, v in json.loads(original)['metrics']['start'].items()), 'Control drift'
    )
    check_development(metrics)
    eligible = []
    for key, m in metrics.items():
        check_groups(m, 1021, ['by_source'])
        network, policy = key.split('-')
        info = d['models'][network]
        require(
            info['other']['count'] == 298
            and info['choice_seconds'] > 0
            and info['peak_mib'] > 0
            and counts[policy] == m['evaluations'],
            'Invalid cost accounting',
        )
        routes = m['by_route']
        require(
            all(routes[r] == metrics[network + '-dual']['by_route'][r] for r in ('span', 'causal')),
            'Non-choice outputs drift',
        )
        if key == 'shared-dual':
            continue
        contrast(d['paired'][key], control, m)
        if (
            routes['option']['correct'] >= 363
            and routes['span']['correct'] >= 50
            and routes['causal']['limited'] <= 33
        ):
            eligible.append(
                (-m['correct'], counts[policy], NETWORKS.index(network), POLICIES.index(policy), key)
            )
    selected = min(eligible)[-1] if eligible else 'raw-dual'
    require(d['selection'] == dict(qualified=bool(eligible), policy=selected), 'Selection rule drift')


def check_panel(d, merge):
    coverage = d['coverage']
    n = coverage['items']
    counts = coverage['by_source']
    missing = set(coverage['missing'])
    expected = {s: 40 - counts.get(s, 0) for s in set(counts) | missing if counts.get(s, 0) < 40}
    require(
        n == 997 == sum(counts.values())
        and len(counts) == coverage['sources'] == 27
        and len(missing) == 11
        and missing.isdisjoint(counts)
        and all(0 < v <= 40 for v in counts.values())
        and coverage['shortfall'] == expected,
        'Panel coverage drift',
    )
    require(d['selection'] == merge['selection'], 'Candidate changed after draw')
    policies = dict(control='shared-dual', candidate=merge['selection']['policy'])
    require(
        set(d['models']) == set(d['metrics']) == set(policies) and set(d['by_route']) == ROUTES,
        'Incomplete panel',
    )
    for k, policy in policies.items():
        model = d['models'][k]
        m = d['metrics'][k]
        check_groups(m, n, ['by_family', 'by_source', 'by_route'])
        by = m['by_route']
        require(
            model['policy'] == policy
            and model['weights'] == merge['models'][policy.split('-')[0]]['weights']
            and model['other']['count'] == n - by['option']['tasks']
            and model['seconds'] > 0
            and model['peak_mib'] > 0
            and model['evaluations'] == 2 * by['option']['tasks']
            and set(by) == ROUTES
            and all(
                0 <= v['limited'] <= v['tasks'] - v['correct'] and 0 <= v['empty'] <= v['tasks']
                for v in by.values()
            )
            and sum(v['cutoffs'] for v in m['by_family'].values()) == sum(v['limited'] for v in by.values())
            and {s: v['tasks'] for s, v in m['by_source'].items()} == counts,
            'Wrong panel policy or counts',
        )
    a, b = d['metrics']['control'], d['metrics']['candidate']
    contrast(d['paired'], a, b)
    for route, row in d['by_route'].items():
        contrast(row, a['by_route'][route], b['by_route'][route])
    for key in ('both_correct', 'both_missed', 'candidate_only', 'control_only'):
        require(sum(x[key] for x in d['by_route'].values()) == d['paired'][key], 'Route pair mismatch')


def check_filter(d, original):
    prior = json.loads(original)
    c = d['coverage']
    require(
        c['source'] == hashlib.sha256(original).hexdigest()
        and c['development'] == 1021
        and c['recall'] == 288,
        'Filter cohort drift',
    )
    require(
        set(d['training']) == set(d['metrics']) == set(d['recall']) == {'filter1', 'filter2'},
        'Missing filtered fit',
    )
    check_development(d['metrics'])
    rows = prior['metrics'] | d['metrics']
    expected = set()
    for i, seed in enumerate(('30125001', '30125002'), 1):
        k = 'filter' + str(i)
        check_fit(rows[k], d['training'][k], prior['coverage']['seeds'][seed])
        info = c['seeds'][seed]
        require(
            info['groups']['fact'] == info['distinct']['fact'] == 1920
            and comparable_counts(rows[k], {'fact'}) == comparable_counts(rows['raw' + str(i)], {'fact'}),
            'Factual exposure drift',
        )
        require(
            all(0 <= d['recall'][k][v] <= 96 for v in ('instruction', 'exposed', 'omitted')), 'Invalid probe'
        )
        for a, b in [('raw' + str(i), k), (k, 'clean' + str(i))]:
            key = b + '_vs_' + a
            expected.add(key)
            contrast(d['paired'][key]['overall'], rows[a], rows[b])
            contrast(
                d['paired'][key]['choices'], rows[a]['by_route']['option'], rows[b]['by_route']['option']
            )
    require(set(d['paired']) == expected, 'Unexpected filter comparison')


def check_curriculum(d, original):
    prior = json.loads(original)
    c = d['coverage']
    require(
        c
        == dict(
            source=hashlib.sha256(original).hexdigest(),
            development=1021,
            recall=288,
            choices=1600,
            window=400,
        ),
        'Curriculum settings drift',
    )
    require(
        set(d['training']) == set(d['metrics']) == set(d['recall']) == {'sorted1', 'sorted2'},
        'Missing ordered fit',
    )
    check_development(d['metrics'])
    for i, seed in enumerate(('30125001', '30125002'), 1):
        a, b = 'raw' + str(i), 'sorted' + str(i)
        before, after = prior['metrics'][a], d['metrics'][b]
        check_fit(after, d['training'][b], prior['coverage']['seeds'][seed])
        tasks = {'option', 'span', 'language', 'fact'}
        require(comparable_counts(before, tasks) == comparable_counts(after, tasks), 'Ordered exposure drift')
        require(
            all(0 <= d['recall'][b][v] <= 96 for v in ('instruction', 'exposed', 'omitted')), 'Invalid probe'
        )
        stats = d['difficulty'][seed]
        losses = stats['loss_by_quarter']
        require(
            0 < stats['moved'] <= 1600 and sorted(losses) == losses and len(losses) == 4, 'Invalid curriculum'
        )
        row = d['paired'][b + '_vs_' + a]
        contrast(row['overall'], before, after)
        contrast(row['choices'], before['by_route']['option'], after['by_route']['option'])


def check_cache(d):
    m = d['metrics']
    fits = d['training']
    arms = {a + i for a in ('fixed', 'varied', 'direct') for i in ('1', '2')}
    c = d['coverage']
    require(
        set(m) == set(fits) == arms | {'start'}
        and c['recall'] == 1056
        and c['draws'] == 7680
        and c['training'] == sum(c['rules'].values()) == 240
        and c['omitted'] == 96,
        'Exposure mismatch',
    )
    sizes = dict(original=240, instruction=240, rewrite=240, joint=240, omitted=96)
    for k, v in m.items():
        item = fits[k]
        require(
            item['probe']['count'] == 1056
            and v['probe_seconds'] > 0
            and all(type(v[f]) is int and 0 <= v[f] <= n for f, n in sizes.items())
            and 0 <= v['all_four'] <= min(v[f] for f in sizes if f != 'omitted')
            and 0 <= v['cutoffs'] <= 1056 - sum(v[f] for f in sizes),
            'Invalid rewrite score',
        )
        if k == 'start':
            continue
        frames = {'fixed': 1, 'varied': 4, 'direct': 0}[k[:-1]]
        require(
            item['cache_bytes'] == frames * 240 * 127 * 768 * 4
            and item['peak_mib'] > 0
            and 0 <= item['build_seconds'] < item['train_seconds']
            and (item['build_seconds'] > 0) == bool(frames)
            and v['training']['tokens'] > v['training']['targets'] >= 7680,
            'Cache size or time drift',
        )
    require(len({m[k]['training']['targets'] for k in arms}) == 1, 'Answer exposure drift')
    expected = set()
    for i in ('1', '2'):
        cached, direct = 'varied' + i, 'direct' + i
        cost = d['performance'][i]
        require(
            cost['speedup'] == fits[direct]['train_seconds'] / fits[cached]['train_seconds']
            and m[cached]['training']['tokens'] == m[direct]['training']['tokens']
            and 0 <= cost['unequal_outputs'] <= 1056,
            'Direct comparison drift',
        )
        for key, bound, field in [
            ('unequal_tensors', 36, 'max_weight'),
            ('unequal_losses', 960, 'max_loss'),
            ('unequal_norms', 960, 'max_norm'),
        ]:
            require(
                0 <= cost[key] <= bound
                and 0 <= cost[field] < math.inf
                and (cost[key] > 0 or cost[field] == 0),
                'Invalid numerical comparison',
            )
        if not cost['unequal_outputs']:
            require(
                all(m[cached][f] == m[direct][f] for f in (*sizes, 'all_four', 'cutoffs')),
                'Equal outputs drift',
            )
        for a, b in [('fixed' + i, cached), (cached, direct), ('start', cached)]:
            key = b + '_vs_' + a
            expected.add(key)
            for f, n in sizes.items():
                check_pairs(d['paired'][key][f], n, m[a][f], m[b][f])
    require(set(d['paired']) == expected, 'Unexpected cache comparison')


def check_queues(data, original, filtered):
    prior = json.loads(original)
    current = json.loads(filtered)
    require(
        data['filter_report'] == hashlib.sha256(filtered).hexdigest() and set(data['seeds']) == {'1', '2'},
        'Queue lineage drift',
    )
    for i, rows in data['seeds'].items():
        seed = '3012500' + i
        exposure = prior['coverage']['seeds'][seed]
        require(
            {src: r['examples'] for src, r in rows.items()} == exposure['draws']['option'],
            'Source coverage drift',
        )
        for r in rows.values():
            n = r['examples']
            require(
                all(
                    type(r[k]) is int and 0 <= r[k] <= n
                    for k in ('prompt_replacements', 'label_replacements', 'position_replacements')
                )
                and all(0 <= v <= r['dev_questions'] for v in r['correct'])
                and len(r['correct']) == len(r['groups']) == 2
                and all(0 < g <= n for g in r['groups']),
                'Invalid queue count',
            )
        require(sum(r['dev_questions'] for r in rows.values()) == 723, 'Queue denominator drift')
        for j, (report, name) in enumerate([(current, 'filter'), (prior, 'clean')]):
            require(
                sum(r['correct'][j] for r in rows.values())
                == report['metrics'][name + i]['by_route']['option']['correct'],
                'Queue score drift',
            )


def check_lengths(run, panel):
    """Post hoc cost diagnostic on saved answers. No scoring key or inference."""
    from statistics import median

    from fastcycle.study_compact import outputs

    for k, expected in {
        'control': (9329, 4, 69, 256, 148.84),
        'candidate': (386, 1, 132, 11, 5.93),
    }.items():
        info = panel['models'][k]['other']
        rows, elapsed = outputs(run / k / 'other.jsonl', info['count'], info)
        lengths = [row['generated_tokens'] for row in rows if row['method'] == 'causal']
        require(
            len(lengths) == panel['metrics'][k]['by_route']['causal']['tasks']
            and (sum(lengths), median(lengths), sum(x <= 2 for x in lengths), max(lengths), round(elapsed, 2))
            == expected,
            'Generation length or timing drift',
        )


def replay(name, raw):
    if name == 'evening':
        check_lengths(ROOT / 'runs/evening-2026-12-30', json.loads(raw))
    if name == 'filter':
        from fastcycle.filter_data import build

        with tempfile.TemporaryDirectory(dir=ROOT / 'runs') as tmp:
            require(
                build(Path(tmp) / 'rebuilt') == json.loads(raw)['coverage']['seeds'],
                'Filter queue replay failed',
            )
    cmd = [
        sys.executable,
        '-m',
        'fastcycle.supervised',
        'audit',
        '--study',
        'study_' + name,
        '--run',
        str(ROOT / 'runs' / f'{name}-2026-12-30'),
        '--plan-sha256',
        PLANS[name],
    ]
    require(subprocess.check_output(cmd, cwd=ROOT, timeout=420) == raw, 'Private audit mismatch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    original = (REPORTS / 'aggregate.json').read_bytes()
    reports = {}
    for name in PUBLISHED:
        raw = (REPORTS / (name + '.json')).read_bytes()
        reports[name] = d = json.loads(raw)
        check_time(name, d)
        if name == 'merge':
            check_merge(d, original)
        elif name == 'filter':
            check_filter(d, original)
            check_queues(json.loads((REPORTS / 'queues.json').read_bytes()), original, raw)
        elif name == 'curriculum':
            check_curriculum(d, original)
        elif name == 'cache':
            check_cache(d)
        else:
            check_panel(d, reports['merge'])
        if args.replay:
            replay(name, raw)
        print(name, 'private replay matched' if args.replay else 'aggregate checks passed', flush=True)


if __name__ == '__main__':
    main()
