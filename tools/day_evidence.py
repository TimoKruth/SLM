"""Portable checks and inference-free local replay for the December 31 CPU studies."""

import argparse
import json
import math
import subprocess
import sys
from datetime import datetime
from statistics import median

from .acquisition_evidence import HALF, check_pair, check_scores
from .overnight_evidence import ROOT, check_pairs, require

PLANS = {
    'position': (
        'position',
        'position',
        'position',
        3300,
        '19:25',
        '2edc6407c92d492375cb54b635804db6f84c522c7eca35bc4de0be723d4cee1a',
    ),
    'neighbors': (
        'neighbors',
        'neighbors',
        'neighbors',
        3600,
        '19:25',
        'e1677f2f0636040314e07ec7c215df944a57a41b9968ed9619c20cdecb49ead3',
    ),
    'weighting': (
        'weighting',
        'weighting',
        'weighting',
        7200,
        '19:25',
        '46c956f29ec3312506e60801dc9a891823ed888c5cade8c351bcd094f710391b',
    ),
    'interaction': (
        'interaction',
        'interaction',
        'interaction',
        5400,
        '19:25',
        '66c343313ee14e2943d4c9626965f7337a414aa2b9c8e87a810df6d440404387',
    ),
    'scale': (
        'scale',
        'scale',
        'scale',
        5400,
        '19:25',
        '17ae7d9d6b399ce96c70a16b9d4c881b921071b76a1da76d299025875c677a7a',
    ),
    'support': (
        'support',
        'support',
        'support',
        3600,
        '19:25',
        '0f65d78339d63ad2bb09b3992c33dfda711bd1e128d2e4de88bae5378b894022',
    ),
    'authors': (
        'author-pairs',
        'author-pairs',
        'authors',
        3600,
        '19:25',
        '4ad875c6ee2a580edeb88a7a39cf61e128a5b18571d5c8bd5f95cdfaf40a7113',
    ),
    'capped': (
        'lexical',
        'capped',
        'lexical',
        1200,
        '18:30',
        '987ceaec3b2d3b52790a256821a85326c409fe030a2a31135b41d8c3b4556c0f',
    ),
    'readout': (
        'readout',
        'readout',
        'readout',
        2400,
        '19:25',
        'bf33faac3b8659a195fee7fb0f692a98fb0059fc715d9f128113e6dd036d2f1f',
    ),
    'context': (
        'context-choice',
        'context-choice',
        'context',
        9000,
        '19:25',
        '3b93fb51c1d41e62155265975a732f74311d43c09d0d54caa53652f6bb53e5a5',
    ),
    'memory': (
        'memory',
        'memory',
        'memory',
        900,
        '19:25',
        '5ae30e8e5a530d58de459ff1bfbb24026e566eaebc8109178f6462371cca940a',
    ),
    'day': (
        'binding-cpu',
        'binding-cpu',
        'binding',
        10800,
        '19:25',
        '59e952803af9a877c95f1394a9939480f8a109d519c4df05e8ffdbf0ccf739f7',
    ),
}
KINDS = ('mixed', 'typed', 'typed-extra', 'mixed-extra')


def check_budget(data, study):
    _, _, phase, limit, end, plan = PLANS[study]
    start, finish = [datetime.fromisoformat(data[k]) for k in ('started', 'finished')]
    require(
        data['plan_sha256'] == plan
        and start.tzinfo
        and finish.tzinfo
        and abs((finish - start).total_seconds() - data['seconds']) < 0.003
        and finish <= datetime.fromisoformat(f'2026-12-31T{end}:00+01:00')
        and 0 < data['phases'][phase] <= data['seconds'] <= limit,
        'Budget drift',
    )
    watch = data['powerwatch']
    require(watch['samples'] == watch['mains'] > 0 and data['available_gib'] >= 12, 'Admission drift')


def check_choices(group, count, arms=frozenset(('control', 'lexical', 'half', 'full'))):
    totals = group['correct']
    require(
        group['tasks'] == count
        and set(totals) == arms
        and set(group['paired']) == set(group['changed']) == arms - {'control'},
        'Choice inventory',
    )
    rows = group['by_source']
    for row in rows.values():
        require(
            set(row) == arms | {'tasks'}
            and all(type(v) is int and 0 <= v <= row['tasks'] for v in row.values()),
            'Source counts',
        )
    require(sum(r['tasks'] for r in rows.values()) == count, 'Source total')
    for k, n in totals.items():
        require(n == sum(r[k] for r in rows.values()), 'Arm total')
        if k == 'control':
            continue
        p = group['paired'][k]
        check_pairs(p, count, totals['control'], n)
        changed = p['control_only'] + p['candidate_only']
        lo, hi = p['interval_pp']
        require(
            p['baseline'] == totals['control']
            and p['candidate'] == n
            and p['tasks'] == count
            and changed <= group['changed'][k] <= changed + p['both_missed']
            and p['delta_pp'] == round(100 * (n - totals['control']) / count, 3)
            and -100 <= lo <= hi <= 100,
            'Pair drift',
        )


def check_capped(data):
    check_budget(data, 'capped')
    coverage = data['coverage']
    fit = data['fit']
    counts = coverage['by_source']
    require(
        len(counts) == 27
        and max(counts.values()) <= 3500
        and sum(counts.values()) == coverage['training'] == fit['rows'] == 78852
        and coverage['development'] == 723
        and fit['steps'] == 4 * math.ceil(78852 / 64),
        'Exposure drift',
    )
    battery = fit['battery']
    require(
        battery['first'] >= 25
        and 20 < battery['minimum'] <= min(battery['first'], battery['last'])
        and battery['samples'] >= 2
        and len(fit['training_loss']) == 4
        and all(math.isfinite(x) and x >= 0 for x in fit['training_loss'])
        and fit['weight_bytes'] == 8 * (1 << 20)
        and 0 < fit['nonzero'] <= 1 << 20,
        'Invalid CPU fit',
    )
    for key, n in [('all', 723), ('many', 277)]:
        check_choices(data[key], n)
    all_rows, many = data['all'], data['many']
    parent = json.loads((ROOT / 'reports/choice-audit-2026-12-30/pairs.json').read_bytes())['models'][
        'shared'
    ]
    require(len(all_rows['by_source']) == len(parent['strata']), 'Missing parent group')
    for cell in parent['strata']:
        row = all_rows['by_source'][cell['source']]
        require(row['control'] == cell['hits'] and row['tasks'] == cell['n'], 'Changed parent')
        require(
            many['by_source'].get(cell['source']) == (row if cell['choices'] >= 4 else None), 'Subset drift'
        )
    require(
        data['advance']
        is (all_rows['correct']['half'] >= 371 and many['correct']['half'] >= many['correct']['control']),
        'Gate drift',
    )


def check_cpu(data, study):
    check_budget(data, study)
    battery = data['battery']
    require(
        data['device'] == 'cpu'
        and battery['start'] >= 35
        and 25 < battery['minimum'] <= min(battery['start'], battery['end'])
        and set(battery['states']) <= {'run', 'rest', 'pace'}
        and battery['states']['run'] > 0
        and battery['paced_seconds']
        == 10 * battery['states'].get('rest', 0) + 4 * battery['states'].get('pace', 0),
        'Invalid CPU history',
    )


def check_day(data):
    check_cpu(data, 'day')
    cov = data['coverage']
    require(
        cov['updates'] == 6144
        and cov['draws'] == 3072
        and cov['probe'] == 768
        and cov['development'] == 30
        and all(
            cov['halves'][k] == dict(types=HALF, branch_positions=n) for k, n in [('a', 138), ('b', 131)]
        ),
        'Binding coverage',
    )
    models = {f'{kind}-{fold}{i}' for kind in KINDS for fold in 'ab' for i in '12'}
    fits, metrics = data['training'], data['metrics']
    require(set(fits) == set(metrics) == models | {'start'}, 'Missing CPU arm')
    total = 0
    for name, row in metrics.items():
        fit = fits[name]
        require(
            fit['probe']['count'] == 768
            and fit['dev']['count'] == 30
            and 0 <= row['development_facts'] <= 30
            and 0 <= row['development_cutoffs'] <= 30
            and 0 <= row['cutoffs'] <= 768,
            'Invalid evaluation',
        )
        total += row['development_seconds'] + row['probe_seconds']
        if name == 'start':
            continue
        t = row['training']
        require(
            fit['cache_bytes'] == 4 * 96 * 63 * 768 * 4
            and fit['peak_mib'] > 0
            and 0 < fit['build_seconds'] < fit['train_seconds']
            and t['tokens'] > t['targets'] >= 3072,
            'Invalid cache or training trace',
        )
        total += fit['train_seconds']
    require(total <= data['seconds'] + 0.002, 'Timing mismatch')
    scores = data['scores']
    check_scores(scores['start'], 192)
    require(set(scores) == {'start', *(k + i for k in KINDS for i in '12')}, 'Unexpected score inventory')
    pairs = data['paired']
    expect = set()
    gate = True
    for i in '12':
        for fold in 'ab':
            training = [metrics[f'{k}-{fold}{i}']['training'] for k in KINDS]
            require(all(t == training[0] for t in training), 'Exposure mismatch')
        for k in KINDS:
            row = scores[k + i]
            for side in ('taught', 'omitted'):
                check_scores(row[side], 192)
                require(
                    0 <= row['wrong_target'][side] <= 192 - row[side]['joint'], 'Invalid wrong-target count'
                )
            require(
                set(row['by_type']) == set(HALF)
                and sum(row['by_type'].values()) == row['taught']['joint']
                and all(0 <= row['by_type'][s] <= 2 * n for s, n in HALF.items()),
                'Type mismatch',
            )
            key = k + i + '_vs_omitted'
            check_pair(pairs[key], row['omitted']['joint'], row['taught']['joint'])
            expect.add(key)
        for before, after in [(0, 3), (1, 2), (0, 1), (3, 2)]:
            x, y = KINDS[before] + i, KINDS[after] + i
            key = y + '_vs_' + x
            check_pair(pairs[key], scores[x]['taught']['joint'], scores[y]['taught']['joint'])
            expect.add(key)
        a, b = [scores[k + i] for k in ('mixed', 'mixed-extra')]
        gate = (
            gate
            and b['taught']['joint'] >= a['taught']['joint'] + 5
            and b['wrong_target']['taught'] < a['wrong_target']['taught']
            and b['taught']['original'] >= a['taught']['original']
            and b['omitted']['joint'] >= a['omitted']['joint']
        )
    require(data['promising'] is gate and set(pairs) == expect, 'Decision or pairing drift')


def check_memory(data):
    check_cpu(data, 'memory')
    require(
        data['coverage'] == dict(classes=96, training=384, test=990, relations=192, development=30, halves=2),
        'Memory inventory',
    )
    stages = data['stages']
    require(
        set(stages) == {'probes', *(f'{k}-{f}' for f in 'ab' for k in ('encode', 'fit', 'predict'))}
        and all(0 < t <= data['seconds'] for t in stages.values())
        and sum(stages.values()) <= data['seconds'] + 0.002,
        'Stage timing',
    )
    require(set(data['sizes']) == {'a', 'b'}, 'Missing fit')
    for s in data['sizes'].values():
        require(
            s['shared_mean'] == 768 * 8
            and s['shared'] == s['shared_mean'] * 96
            and s['words'] == s['word_mean'] * 96
            and s['word_mean'] > 0
            and s['combined'] == s['shared'] + s['words']
            and s['vocab'] > 0,
            'Fit size',
        )
    arms = data['arms']
    require(
        set(arms) == {'words', 'shared', 'combined'} and set(data['paired']) == {'shared', 'combined'},
        'Memory arms',
    )
    for name, row in arms.items():
        dev = row['development_accepted']
        require(
            set(dev) == {'a', 'b'} and all(type(n) is int and 0 <= n <= 30 for n in dev.values()),
            'Invalid coverage',
        )
        rel = row['relation']
        require(0 <= rel['reused'] <= rel['accepted'] <= 192, 'Relation counts')
        for side in ('taught', 'omitted'):
            require(set(row[side]) == {'original', 'instruction', 'wording', 'joint'}, 'Missing form')
            for r in row[side].values():
                require(
                    set(r) == {'forced', 'correct', 'accepted'}
                    and all(type(n) is int and 0 <= n <= 192 for n in r.values())
                    and r['correct'] <= min(r['accepted'], r['forced'])
                    and r['forced'] - r['correct'] <= 192 - r['accepted']
                    and (side == 'taught' or r['forced'] == 0),
                    'Invalid memory result',
                )
        if name == 'words':
            continue
        p = data['paired'][name]
        a = arms['words']['taught']['joint']['correct']
        b = row['taught']['joint']['correct']
        check_pairs(p, 192, a, b)
        lo, hi = p['interval_pp']
        require(
            p['baseline'] == a
            and p['candidate'] == b
            and p['tasks'] == 192
            and -100 <= lo <= hi <= 100
            and p['delta_pp'] == round(100 * (b - a) / 192, 3),
            'Memory contrast',
        )
    p = data['paired']['combined']
    row = arms['combined']
    gate = (
        p['candidate'] - p['baseline'] >= 5
        and p['interval_pp'][0] > 0
        and row['omitted']['joint']['accepted'] <= 9
        and row['relation']['accepted'] <= 19
    )
    require(data['promising'] is gate, 'Memory gate')


def check_readout(data):
    check_cpu(data, 'readout')
    cov = data['coverage']
    require(
        cov['probe'] == 768
        and cov['development'] == 30
        and cov['updates'] == 3072
        and set(cov['halves']) == set(data['setup']) == {'a', 'b'},
        'Readout inventory',
    )
    fits = data['training']
    metrics = data['metrics']
    names = {f'{kind}-{fold}{i}' for kind in ('local', 'persistent') for fold in 'ab' for i in '12'}
    require(set(fits) == set(metrics) == names, 'Missing readout fit')
    total = 0.0
    for fold, n in [('a', 2032), ('b', 1976)]:
        setup = data['setup'][fold]
        require(
            cov['halves'][fold] == dict(rows=384, targets=n, width=9)
            and setup['seconds'] > 0
            and setup['bytes'] == 4 * 384 * (10 * 768 + 18),
            'Feature layout',
        )
        total += setup['seconds']
    for name in names:
        fit = fits[name]
        r = metrics[name]
        t = r['training']
        require(
            fit['peak_mib'] > 0
            and fit['adapter_bytes'] >= 712704 * 4
            and fit['train_seconds'] > 0
            and fit['probe']['count'] == 768
            and fit['dev']['count'] == 30
            and 0 <= r['cutoffs'] <= 768
            and 0 <= r['development_facts'] <= 30
            and 0 <= r['development_cutoffs'] <= 30
            and t['tokens'] > t['targets'] == 8 * cov['halves'][name[-2]]['targets'],
            'Readout trace',
        )
        total += fit['train_seconds'] + r['probe_seconds'] + r['development_seconds']
    require(total <= data['seconds'] + 0.002, 'Timing mismatch')
    scores = data['scores']
    require(
        set(scores) == {'local1', 'persistent1', 'local2', 'persistent2'}
        and set(data['paired']) == {'1', '2'},
        'Readout contrasts',
    )
    gate = True
    for i in '12':
        for fold in 'ab':
            a, b = [f'{kind}-{fold}{i}' for kind in ('local', 'persistent')]
            require(
                fits[a]['init'] == fits[b]['init'] and metrics[a]['training'] == metrics[b]['training'],
                'Unmatched exposures',
            )
        a, b = [scores[k + i] for k in ('local', 'persistent')]
        for row in (a, b):
            for side in ('taught', 'omitted'):
                check_scores(row[side], 192)
                require(0 <= row['wrong_target'][side] <= 192 - row[side]['joint'], 'Substitutions')
            require(
                set(row['by_type']) == set(HALF)
                and all(0 <= row['by_type'][k] <= 2 * n for k, n in HALF.items())
                and sum(row['by_type'].values()) == row['taught']['joint'],
                'Question types',
            )
        check_pair(data['paired'][i], a['taught']['joint'], b['taught']['joint'])
        gate = (
            gate
            and b['taught']['joint'] >= a['taught']['joint'] + 5
            and b['taught']['original'] >= a['taught']['original']
            and b['omitted']['joint'] >= a['omitted']['joint']
            and b['wrong_target']['taught'] < a['wrong_target']['taught']
        )
    require(data['promising'] is gate, 'Readout gate')


def check_context(data):
    check_cpu(data, 'context')
    cov = data['coverage']
    by_source = cov['by_source']
    fit = data['fit']
    require(
        len(by_source) == 27
        and all(0 < n <= 1000 for n in by_source.values())
        and sum(by_source.values()) == cov['training'] == fit['train']['rows'] == 23943
        and cov['development'] == fit['eval']['rows'] == 723
        and cov['encoded_tokens'] == 4733332
        and fit['train']['padded'] + fit['eval']['padded'] >= cov['encoded_tokens'],
        'Context training set',
    )
    for section in ('first', 'second'):
        f = fit[section]
        require(
            f['steps'] == 3 * math.ceil(23943 / 64)
            and f['weight_bytes'] == 4 * 2305 * 64
            and len(f['loss']) == 3
            and all(0 <= v < math.inf for v in f['loss']),
            'Context fit',
        )
    require(
        fit['first']['steps'] + fit['second']['steps'] == cov['steps'] == 2250
        and all(r['seconds'] > 0 for r in fit.values())
        and sum(r['seconds'] for r in fit.values()) <= data['seconds'] + 0.001,
        'Context timing',
    )
    arms = {'control', 'first', 'second', 'mean'}
    for k, n in [('all', 723), ('small', 446), ('many', 277)]:
        check_choices(data[k], n, arms)
    all_rows, small, many = [data[k] for k in ('all', 'small', 'many')]
    a = all_rows['correct']
    require(
        set(small['by_source']).isdisjoint(many['by_source'])
        and (small['by_source'] | many['by_source']) == all_rows['by_source'],
        'Partition drift',
    )
    require(abs(a['control'] - 363) <= data['previous_changes'] <= 723, 'Stored control drift')
    for k in arms - {'control'}:
        require(
            all_rows['changed'][k] == small['changed'][k] + many['changed'][k]
            and all(
                all_rows['paired'][k][v] == small['paired'][k][v] + many['paired'][k][v]
                for v in ('both_correct', 'both_missed', 'candidate_only', 'control_only')
            ),
            'Paired partition',
        )
    gate = (
        a['mean'] >= a['control'] + 8
        and min(a['first'], a['second']) > a['control']
        and all(group['correct']['mean'] >= group['correct']['control'] for group in (small, many))
    )
    require(data['advance'] is gate, 'Context gate')


def check_interaction(data):
    check_cpu(data, 'interaction')
    c = data['coverage']
    require(
        c['updates'] == 4500
        and len(c['by_source']) == 27
        and sum(c['by_source'].values()) == 23943
        and all(0 < n <= 1000 for n in c['by_source'].values())
        and c['train']
        == dict(rows=23943, choices=76530, tokens=1731313, clipped=dict(stems=6018, options=865))
        and c['eval'] == dict(rows=723, choices=2353, tokens=52516, clipped=dict(stems=180, options=49)),
        'Token inventory',
    )
    fits = data['fits']
    require(
        set(fits) == {'uniform1', 'uniform2', 'attention1', 'attention2'}
        and all(fits['uniform' + i]['init'] == fits['attention' + i]['init'] for i in '12')
        and fits['uniform1']['init'] != fits['uniform2']['init'],
        'Pair mismatch',
    )
    total = data['setup']
    require(total > 0, 'Missing setup')
    for f in fits.values():
        require(
            len(f['loss']) == 3
            and all(0 <= v < math.inf for v in f['loss'])
            and 0 <= f['max_error'] <= 1e-5
            and min(f['peak_mib'], f['seconds'], f['evaluation_seconds']) > 0,
            'Bad alignment fit',
        )
        total += f['seconds'] + f['evaluation_seconds']
    require(total <= data['phases']['interaction'] + 0.002, 'Timing mismatch')
    arms = set(fits) | {'uniform', 'attention', 'control'}
    for name, n in [('all', 723), ('small', 446), ('many', 277)]:
        group = data[name]
        check_choices(group, n, arms)
        a = group['correct']
        r = group['alignment']
        check_pairs(r, n, a['uniform'], a['attention'])
        lo, hi = r['interval_pp']
        require(
            r['tasks'] == n
            and r['baseline'] == a['uniform']
            and r['candidate'] == a['attention']
            and r['delta_pp'] == round(100 * (a['attention'] - a['uniform']) / n, 3)
            and -100 <= lo <= hi <= 100,
            'Alignment contrast',
        )
    all_rows, small, many = [data[k] for k in ('all', 'small', 'many')]
    require(
        set(small['by_source']).isdisjoint(many['by_source'])
        and small['by_source'] | many['by_source'] == all_rows['by_source'],
        'Source partition',
    )
    for k in arms - {'control'}:
        require(all_rows['changed'][k] == small['changed'][k] + many['changed'][k], 'Changed choices')
    for k in (arms - {'control'}) | {'alignment'}:
        a, b, c = [g['alignment'] if k == 'alignment' else g['paired'][k] for g in (all_rows, small, many)]
        require(
            all(
                a[v] == b[v] + c[v] for v in ('both_correct', 'both_missed', 'candidate_only', 'control_only')
            ),
            'Paired partition',
        )
    a = all_rows['correct']
    require(
        a['control'] == 363 and small['correct']['control'] == 259 and many['correct']['control'] == 104,
        'Prior control',
    )
    advance = (
        a['attention'] >= 371
        and a['attention'] > a['uniform']
        and min(a['attention1'], a['attention2']) > 363
        and small['correct']['attention'] >= 259
        and many['correct']['attention'] >= 104
    )
    require(data['advance'] is advance, 'Attention gate')


def check_authors(data):
    check_selectors(data, 'authors', ('uniform', 'learned'), '12')


def check_selectors(data, study, kinds, seeds):
    check_cpu(data, study)
    verify_selector_group(data, study, kinds, seeds, study, data['phases'][PLANS[study][2]])


def verify_selector_group(data, study, kinds, seeds, cohort, budget):
    shared = study != 'authors'
    weighted = study not in ('authors', 'scale')
    cov = data['coverage']
    require(
        cov['records'] == 192
        and cov['probes'] == 1152
        and cov['updates'] == 2 * len(kinds) * 384 * len(seeds)
        and set(cov['halves']) == set(data['setup']) == {'a', 'b'},
        'Author inventory',
    )
    fits = data['training']
    metrics = data['metrics']
    names = {f'{kind}-{fold}{i}' for kind in kinds for fold in 'ab' for i in seeds}
    require(set(fits) == set(metrics) == names, 'Missing selector fit')
    total = 0.0
    targets = (1720, 1888) if cohort == 'neighbors' else (2416, 2408)
    for fold, n in zip('ab', targets, strict=True):
        setup = data['setup'][fold]
        require(
            cov['halves'][fold] == dict(training=384, targets=n, width=9)
            and setup['seconds'] > 0
            and setup['bytes'] == 4 * 384 * ((15 if study in ('weighting', 'neighbors') else 12) * 768 + 18),
            'Selector feature layout',
        )
        total += setup['seconds']
    for name in names:
        fit = fits[name]
        r = metrics[name]
        t = r['training']
        learned = not name.startswith('uniform')
        require(
            fit['peak_mib'] > 0
            and fit['adapter_bytes'] >= 4 * (712704 + 1536 * learned)
            and fit['train_seconds'] > 0
            and (shared or (fit['probe']['count'] == 1152 and r['evaluation_seconds'] > 0))
            and t['tokens'] > t['targets'] == 8 * cov['halves'][name[-2]]['targets'],
            'Selector trace',
        )
        total += fit['train_seconds'] + (0 if shared else r['evaluation_seconds'])
        require(
            len(fit['gates']) == 2
            and all(
                len(g) == 2
                and min(g) >= 0
                and max(g) <= 1
                and abs(sum(g) - 1) < 1e-5
                and (learned or g == [0.5, 0.5])
                for g in fit['gates']
            ),
            'Bad slot weights',
        )
        for side in ('taught', 'omitted'):
            require(set(r[side]) == {'seen', 'new', 'changed'}, 'Missing pair condition')
            for c in r[side].values():
                require(
                    set(c) == {'tasks', 'correct', 'other', 'cutoffs', 'pairs'}
                    and c['tasks'] == 192
                    and all(type(n) is int and n >= 0 for n in c.values())
                    and c['correct'] + c['other'] + c['cutoffs'] <= 192
                    and 4 * c['pairs'] <= c['correct'] <= 144 + c['pairs'],
                    'Impossible swaps',
                )
    if shared:
        cache = data['cache']
        rows = cache['comparisons']
        require(
            len(rows) == 12
            and cache['checked'] == cov['checked'] == 12 * 8 * len(names)
            and all(
                row['direct_first'] is (j % 2 == 0) and min(row['direct'], row['shared']) > 0
                for j, row in enumerate(rows)
            )
            and sum(row['direct'] + row['shared'] for row in rows) < cache['seconds'],
            'Invalid decoder check',
        )
        total += cache['seconds']
    require(total <= budget + 0.002, 'Timing mismatch')
    scores = data['scores']
    contrasts = {k + i for k in kinds[1:] for i in seeds} if weighted else set(seeds)
    require(
        set(scores) == {k + i for k in kinds for i in seeds} and set(data['paired']) == contrasts,
        'Selector contrasts',
    )
    gate = True
    for i in seeds:
        for fold in 'ab':
            first, *others = [f'{kind}-{fold}{i}' for kind in kinds]
            require(
                all(
                    fits[first]['init'] == fits[n]['init']
                    and metrics[first]['training'] == metrics[n]['training']
                    for n in others
                ),
                'Training mismatch',
            )
        for kind in kinds:
            summary = scores[kind + i]
            require(set(summary) == {'taught', 'omitted'}, 'Missing comparison')
            for side in summary:
                require(set(summary[side]) == {'seen', 'new', 'changed'}, 'Unexpected conditions')
                for form, result in summary[side].items():
                    a, b = [metrics[f'{kind}-{fold}{i}'][side][form] for fold in 'ab']
                    require(result == {k: a[k] + b[k] for k in a}, 'Pair total mismatch')
        for kind in kinds[1:]:
            a, b = [scores[k + i]['taught']['changed'] for k in (kinds[0], kind)]
            p = data['paired'][kind + i if weighted else i]
            check_pairs(p, 96, a['pairs'], b['pairs'])
            lo, hi = p['interval_pp']
            require(
                p['baseline'] == a['pairs']
                and p['candidate'] == b['pairs']
                and p['tasks'] == 96
                and -100 <= lo <= hi <= 100
                and p['delta_pp'] == round(100 * (b['pairs'] - a['pairs']) / 96, 3),
                'Selector interval',
            )
            gate = gate and b['pairs'] >= a['pairs'] + 5 and lo > 0 and b['other'] < a['other']
    if not shared:
        require(data['promising'] is gate, 'Selector gate')
    return total


def check_scale(data):
    kinds = ('ordinary', 'scaled')
    seeds = '123456'
    check_selectors(data, 'scale', kinds, seeds)
    routing = {}
    change = []
    errors = 0
    for i in seeds:
        routing[i] = [
            all(data['training'][f'{k}-{fold}{i}']['gates'][j][j] >= 0.9 for fold in 'ab' for j in (0, 1))
            for k in kinds
        ]
        a, b = [data['scores'][k + i]['taught']['changed'] for k in kinds]
        change.append(b['pairs'] - a['pairs'])
        errors += b['other'] - a['other']
    gains = list(routing.values()).count([False, True])
    losses = list(routing.values()).count([True, False])
    n = gains + losses
    probability = sum(math.comb(n, k) for k in range(n + 1) if abs(2 * k - n) >= abs(gains - losses)) / 2**n
    require(
        routing == data['routing']
        and data['wins'] == gains
        and data['losses'] == losses
        and data['sign_probability'] == probability
        and data['median_change'] == median(change),
        'Routing summary',
    )
    stable = sum(b for _, b in routing.values())
    require(
        data['promising'] is (stable >= 5 and gains > losses and median(change) > 0 and errors < 0),
        'Scale decision',
    )


def check_weighting(data):
    check_field_study(data, 'weighting', ('base', 'rare', 'double', 'both'))


def check_neighbors(data):
    check_field_study(data, 'neighbors', ('base', 'both'))
    draw = data['coverage']['draw']
    require(
        draw == dict(eligible=39273, edges=14548, pairs=96, minimum=0.4, median=0.5, maximum=5 / 6),
        'Lexical draw changed',
    )


def check_field_study(data, study, kinds):
    seeds = '123456'
    check_selectors(data, study, kinds, seeds)
    routing = {
        k + i: all(data['training'][f'{k}-{fold}{i}']['gates'][j][j] >= 0.90 for fold in 'ab' for j in (0, 1))
        for k in kinds
        for i in seeds
    }
    require(routing == data['routing'], 'Slot assignment')
    for f in 'ab':
        digest = data['setup'][f]['frequencies']
        require(
            isinstance(digest, str) and len(digest) == 64 and all(t in '0123456789abcdef' for t in digest),
            'Frequency digest',
        )

    def metric(k, i):
        return data['scores'][k + i]['taught']['changed']

    changes = [metric('both', i)['pairs'] - metric('base', i)['pairs'] for i in seeds]
    wins = sum(v > 0 for v in changes)
    losses = sum(v < 0 for v in changes)
    n = wins + losses
    probability = sum(math.comb(n, k) for k in range(n + 1) if abs(2 * k - n) >= abs(wins - losses)) / 2**n
    require(
        data['wins'] == wins
        and data['losses'] == losses
        and data['sign_probability'] == probability
        and data['median_change'] == median(changes),
        'Seed differences',
    )
    fewer = sum(metric('both', i)['other'] - metric('base', i)['other'] for i in seeds) < 0
    gate = (
        min(changes) > 0 and median(changes) >= 5 and fewer and sum(routing['both' + i] for i in seeds) >= 5
    )
    require(data['promising'] is gate, 'Field weighting gate')


def check_position(data):
    check_cpu(data, 'position')
    cov = data['coverage']
    require(
        cov['updates'] == 12288 and set(cov['sets']) == set(data['sets']) == {'authors', 'neighbors'},
        'Missing position cohort',
    )
    elapsed = 0.0
    decisions = []
    kinds = ('base', 'position')
    for key, ids in [('authors', '1234'), ('neighbors', '5678')]:
        group = data['sets'][key]
        elapsed += verify_selector_group(
            group | {'coverage': cov['sets'][key]}, 'position', kinds, ids, key, data['phases']['position']
        )
        counts, passes = {}, {}
        for i in ids:
            for k in kinds:
                passes[k + i] = all(
                    group['training'][f'{k}-{fold}{i}']['gates'][j][j] >= 0.90
                    for fold in 'ab'
                    for j in (0, 1)
                )
                counts[k + i] = {
                    side: sum(c['cutoffs'] for c in forms.values())
                    for side, forms in group['scores'][k + i].items()
                }
        require(counts == group['stops'] and passes == group['routing'], 'Position counts')
        differences = [sum(counts['position' + i].values()) - sum(counts['base' + i].values()) for i in ids]
        wins = sum(d < 0 for d in differences)
        losses = sum(d > 0 for d in differences)
        n = wins + losses
        probability = (
            sum(math.comb(n, k) for k in range(n + 1) if abs(2 * k - n) >= abs(wins - losses)) / 2**n
        )
        changes = {
            field: [
                group['scores']['position' + i]['taught']['changed'][field]
                - group['scores']['base' + i]['taught']['changed'][field]
                for i in ids
            ]
            for field in ('pairs', 'correct', 'other')
        }
        require(
            changes == group['changes']
            and wins == group['wins']
            and losses == group['losses']
            and probability == group['sign_probability'],
            'Position contrast',
        )
        decisions.append(
            wins >= 3
            and min(median(changes[k]) for k in ('pairs', 'correct')) >= 0
            and sum(changes['other']) <= 0
        )
        require(group['passed'] is decisions[-1], 'Position cohort rule')
    require(
        elapsed <= data['phases']['position'] + 0.002 and data['promising'] is all(decisions),
        'Combined position rule',
    )


def check_packing(data):
    check_cpu(data, 'packing')
    c = data['coverage']
    rows = data['batches']
    methods = ['current', 'packed']
    require(
        c['batches'] == len(rows) == 13
        and c['group'] == 4
        and c['steps'] == 16
        and c['heads'] == 24
        and c['rows'] == 8
        and 0 < c['minimum'] < c['maximum'] <= 1008
        and data['checked'] == 2496
        and data['measured'] == 2304,
        'Decoder inventory',
    )
    for j, r in enumerate(rows):
        require(
            r['index'] == j
            and r['order'] == (methods if j == 0 or j % 2 else methods[::-1])
            and all(set(r[k]) == set(methods) for k in ('rows', 'seconds', 'peak_bytes'))
            and all(
                0 < r['seconds'][k] < math.inf
                and type(r['peak_bytes'][k]) is int
                and r['peak_bytes'][k] > 0
                and type(r['rows'][k]) is int
                for k in methods
            )
            and 0 <= r['rows']['packed'] <= r['rows']['current'] <= 24 * 8 * 15
            and r['rows']['current'] % 8 == 0,
            'Invalid paired measurement',
        )
    total = sum(sum(r['seconds'].values()) for r in rows)
    seconds = {k: sum(r['seconds'][k] for r in rows[1:]) for k in methods}
    peaks = {k: max(r['peak_bytes'][k] for r in rows) for k in methods}
    ratios = [r['seconds']['current'] / r['seconds']['packed'] for r in rows[1:]]
    wins = sum(r > 1 for r in ratios)
    ratio = seconds['current'] / seconds['packed']
    require(
        total <= data['phases']['packing'] + 0.002
        and seconds == data['seconds_by_method']
        and peaks == data['peak_bytes']
        and data['wins'] == wins
        and data['ratio'] == ratio
        and data['median_ratio'] == median(ratios),
        'Timing drift',
    )
    require(
        data['recommend'] is (ratio >= 1.1 and wins >= 9 and peaks['packed'] <= 2**31),
        'Decoder recommendation',
    )


def check_support(data):
    check_cpu(data, 'support')
    coverage = data['coverage']
    draw = coverage['draw']
    sources = draw['sources']
    require(
        len(sources) == 12
        and sum(sources.values()) == draw['tasks'] == 923
        and all(0 < n <= min(draw['available'][k], 100) for k, n in sources.items())
        and draw['overlap'] == 16
        and draw['scanned'] == dict(train=2343583, dev=87272, confirmation=85129)
        and len(coverage['training']) == 9
        and sum(coverage['training'].values()) == 8205,
        'External coverage',
    )
    models = data['models']
    require(
        set(models) == {'supported', 'independent', 'prior'}
        and set(data['coefficients']) == set(models) | {'scale'}
        and all(
            len(x) == (4 if k == 'prior' else 10) and all(math.isfinite(v) for v in x)
            for k, x in data['coefficients'].items()
        )
        and min(data['coefficients']['scale']) > 0
        and all(
            0 <= r['steps'] < 40 and 0 <= r['gradient'] < 1e-6 and 0 <= r['loss'] < math.inf
            for r in models.values()
        ),
        'Fit drift',
    )
    index = data['index']
    require(
        index['documents'] > 1000
        and index['terms'] > 0
        and len(index['by_source']) == 8
        and min(index['by_source'].values()) > 0,
        'Document coverage',
    )
    stages = data['stages']
    require(
        set(stages) == {'index', 'training_features', 'fit', 'external_features', 'inference'}
        and min(stages.values()) > 0
        and sum(stages.values()) <= data['seconds'] + 0.001,
        'Support timing',
    )
    table = data['by_subject']
    a = data['correct']
    require(
        set(a) == set(models) | {'control'}
        and set(table) == set(sources)
        and all(
            row['tasks'] == sources[k]
            and set(row) == set(a) | {'tasks'}
            and all(type(n) is int and 0 <= n <= sources[k] for n in row.values())
            for k, row in table.items()
        )
        and all(sum(row[k] for row in table.values()) == v for k, v in a.items()),
        'Subject totals',
    )
    macro = 100 * sum((v['supported'] - v['control']) / v['tasks'] for v in table.values()) / len(table)
    paired = data['paired']
    require(set(paired) == set(models) | {'vs_prior'} and data['macro_pp'] == round(macro, 6), 'Macro drift')
    for k, r in paired.items():
        base, new = (a['prior'], a['supported']) if k == 'vs_prior' else (a['control'], a[k])
        check_pairs(r, 923, base, new)
        lo, hi = r['interval_pp']
        require(
            r['tasks'] == 923
            and r['baseline'] == base
            and r['candidate'] == new
            and -100 <= lo <= hi <= 100
            and r['delta_pp'] == round(100 * (new - base) / 923, 3),
            'External contrast',
        )
    require(
        data['advance']
        is (macro > 0 and min(paired[k]['interval_pp'][0] for k in ('supported', 'vs_prior')) > 0),
        'Support decision',
    )


CHECKS = {
    'capped': check_capped,
    'day': check_day,
    'memory': check_memory,
    'readout': check_readout,
    'context': check_context,
    'interaction': check_interaction,
    'authors': check_authors,
    'scale': check_scale,
    'weighting': check_weighting,
    'neighbors': check_neighbors,
    'position': check_position,
    'support': check_support,
}


def completed(rows, root=ROOT):
    """Match every published CPU aggregate to its registered execution and time window."""
    require(set(PLANS) == set(CHECKS), 'Missing result verifier')
    paths = {f'reports/{plan[0]}-2026-12-31/aggregate.json': k for k, plan in PLANS.items()}
    require(len(paths) == len(PLANS), 'Ambiguous report directory')
    seen = set()
    end = None
    jobs = []
    for row in rows:
        for path in row['evidence']:
            if not path.endswith('-2026-12-31/aggregate.json'):
                continue
            require(path in paths and path not in seen, 'Unknown or repeated CPU report')
            seen.add(path)
            key = paths[path]
            folder, run, _, limit, cutoff, _ = PLANS[key]
            require(
                row['origin'] == 'prospective'
                and row['status'] == 'completed'
                and row['runs'] == [run + '-2026-12-31']
                and f'reports/{folder}-2026-12-31/REPORT.md' in row['evidence'],
                'Misassigned CPU report',
            )
            raw = (root / path).read_bytes()
            data = json.loads(raw)
            start, finish = [datetime.fromisoformat(data[k]) for k in ('started', 'finished')]
            stop = datetime.fromisoformat('2026-12-31T' + cutoff + ':00+01:00')
            require(
                start.utcoffset() == finish.utcoffset() == stop.utcoffset()
                and start.date() == finish.date() == stop.date()
                and row['when'] == f'{start:%Y-%m-%d %H:%M:%S}–{finish:%H:%M:%S}',
                'Registration time mismatch',
            )
            require(
                (end is None or start >= end)
                and start < finish <= stop
                and (stop - start).total_seconds() >= limit,
                'Overlapping or inadmissible CPU run',
            )
            end = finish
            jobs.append((key, raw))
    require(seen == {p for p in paths if (root / p).is_file()}, 'Missing CPU registration')
    return jobs


def verify(key, raw, replay):
    _, run, _, _, _, digest = PLANS[key]
    CHECKS[key](json.loads(raw))
    print(f'{key}: verified counts, comparisons, power, deadlines and decision')
    if replay:
        command = [
            sys.executable,
            '-m',
            'fastcycle.supervised',
            'audit',
            '--study',
            'study_' + key,
            '--run',
            str(ROOT / f'runs/{run}-2026-12-31'),
            '--plan-sha256',
            digest,
        ]
        require(subprocess.check_output(command, cwd=ROOT, timeout=420) == raw, 'Private replay mismatch')
        print('Reconstructed the aggregate from pinned artifacts and journals')
        if key in ('authors', 'scale', 'weighting', 'neighbors', 'position'):
            from .slot_evidence import check

            check(ROOT / f'runs/{run}-2026-12-31', key, json.loads(raw))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=[*PLANS, 'all'])
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    if args.study == 'all':
        rows = json.loads((ROOT / 'research/experiments.json').read_bytes())
        jobs = completed(rows)
        require(jobs, 'No public CPU campaigns')
        for k, raw in jobs:
            verify(k, raw, args.replay)
    else:
        folder = PLANS[args.study][0]
        verify(args.study, (ROOT / f'reports/{folder}-2026-12-31/aggregate.json').read_bytes(), args.replay)


if __name__ == '__main__':
    main()
