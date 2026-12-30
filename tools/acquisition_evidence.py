"""Portable consistency checks and private, inference-free replay of the acquisition study."""

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime

from .overnight_evidence import ROOT, check_pairs, require

REPORTS = ROOT / 'reports/acquisition-2026-12-30'
RUN = ROOT / 'runs/acquisition-2026-12-30'
PLAN = '26f9cd60b67946dcad24649185b16974b76b38fed0b2cffae8e76ab3e9db7222'
HALF = dict(author=24, composer=8, country=16, director=24, year=24)
KINDS = ('plain-spaced', 'plain-cluster', 'rewrite-cluster', 'rewrite-spaced')
MEASURES = ('original', 'instruction', 'wording', 'joint', 'all_four')
CONDITIONS = {kind + i for kind in KINDS for i in '12'}
FITS = {f'{kind}-{fold}{i}' for kind in KINDS for i in '12' for fold in 'ab'}


def check_pair(row, base, new):
    check_pairs(row, 192, base, new)
    lo, hi = row['interval_pp']
    require(
        row['tasks'] == 192
        and row['baseline'] == base
        and row['candidate'] == new
        and row['delta_pp'] == round(100 * (new - base) / 192, 3)
        and -100 <= lo <= hi <= 100,
        'Invalid paired estimate',
    )


def check_scores(counts, total):
    require(
        set(counts) == set(MEASURES)
        and all(type(n) is int and 0 <= n <= total for n in counts.values())
        and max(0, sum(counts[k] for k in MEASURES[:-1]) - 3 * total)
        <= counts['all_four']
        <= min(counts[k] for k in MEASURES[:-1]),
        'Invalid probe counts',
    )


def check(data):
    elapsed = (
        datetime.fromisoformat(data['finished']) - datetime.fromisoformat(data['started'])
    ).total_seconds()
    require(
        data['plan_sha256'] == PLAN
        and abs(data['seconds'] - elapsed) < 0.003
        and 0 < data['phases']['acquisition'] <= data['seconds'] <= 1200,
        'Budget or plan drift',
    )
    watch = data['powerwatch']
    require(watch['samples'] == watch['mains'] > 0 and data['available_gib'] >= 12, 'Admission drift')
    require(
        data['coverage']
        == dict(
            by_half=HALF,
            probe=768,
            development=30,
            updates=6144,
            median_gap=[[12, 3], [12, 3]],
            window=96,
            draws=3072,
        ),
        'Exposure drift',
    )
    metrics, fits, scores = data['metrics'], data['training'], data['scores']
    require(
        set(fits) == set(metrics) == FITS | {'start'} and set(scores) == CONDITIONS | {'start'}, 'Missing fit'
    )
    require(
        scores['start'] == dict(original=1, instruction=1, wording=1, joint=1, all_four=0)
        and metrics['start']['development_facts'] == 0,
        'Parent control drift',
    )
    for key in ('weights', 'steps'):
        hashes = {fits[name][key] for name in FITS}
        require(len(hashes) == 16 and all(re.fullmatch('[a-f0-9]{64}', h) for h in hashes), 'Fit hash drift')
    total = 0
    for name, item in fits.items():
        row = metrics[name]
        require(
            item['probe']['count'] == 768
            and item['dev']['count'] == 30
            and 0 <= row['development_facts'] <= 30
            and 0 <= row['development_cutoffs'] <= 30
            and 0 <= row['cutoffs'] <= 768
            and row['probe_seconds'] > 0
            and row['development_seconds'] > 0,
            'Invalid evaluation',
        )
        total += row['probe_seconds'] + row['development_seconds']
        if name == 'start':
            continue
        training = row['training']
        require(
            training['tokens'] > training['targets'] >= 3072
            and item['cache_bytes'] == 8 * 96 * 63 * 768 * 4
            and 0 < item['build_seconds'] < item['train_seconds']
            and item['peak_mib'] > 0,
            'Training cost drift',
        )
        total += item['train_seconds']
    require(total <= data['seconds'] + 0.002, 'Timing mismatch')
    for fold in 'ab':
        targets = set()
        for kind in ('plain', 'rewrite'):
            arms = [metrics[f'{kind}-{s}-{fold}{i}']['training'] for i in '12' for s in ('spaced', 'cluster')]
            require(all(r == arms[0] for r in arms), 'Order changed token exposure')
            targets.add(arms[0]['targets'])
        require(len(targets) == 1, 'Wording changed targets')
    check_scores(scores['start'], 192)
    expected = set()
    for name in CONDITIONS:
        v = scores[name]
        for side in ('taught', 'omitted'):
            check_scores(v[side], 192)
        require(
            set(v['by_type']) == set(HALF)
            and all(0 <= v['by_type'][k] <= 2 * n for k, n in HALF.items())
            and sum(v['by_type'].values()) == v['taught']['joint'],
            'Type count drift',
        )
        key = name + '_vs_omitted'
        expected.add(key)
        check_pair(data['paired'][key], v['omitted']['joint'], v['taught']['joint'])
    for i in '12':
        for a, b in [
            ('plain-spaced', 'rewrite-spaced'),
            ('plain-cluster', 'rewrite-cluster'),
            ('plain-cluster', 'plain-spaced'),
            ('rewrite-cluster', 'rewrite-spaced'),
        ]:
            key = b + i + '_vs_' + a + i
            expected.add(key)
            check_pair(
                data['paired'][key], scores[a + i]['taught']['joint'], scores[b + i]['taught']['joint']
            )
    require(set(data['paired']) == expected, 'Unexpected contrasts')


def verify_packed():
    """Compare actual token and target-mask bytes using logged batch IDs."""
    from collections import Counter

    from fastcycle.acquisition_data import frames, pack
    from fastcycle.study_acquisition import FACTS, half, questions
    from fastcycle.study_joint import parent
    from slm.artifacts import load_tokenizer
    from tools.screen_report import read

    tok = load_tokenizer(parent())
    rows = read(FACTS)

    def prefix(q):
        return tuple(tok.encode('<bos><question>\n' + q + '\n<answer>\n').ids)

    trained = {prefix(q) for row in rows for q in frames(row, True)}
    original, changed = [set(map(prefix, group)) for group in (questions(rows)[:192], questions(rows)[192:])]
    require(len(trained) == 1536 and len(original) == 192 and original <= trained, 'Training prefix drift')
    require(len(changed) == 576 and trained.isdisjoint(changed), 'Changed probe prefix leaked')
    for fold in 'ab':
        for variant in ('plain', 'rewrite'):
            ids, masks = pack(tok, half(rows, fold), variant == 'rewrite')
            for seed in '12':
                tables = []
                for mode in ('spaced', 'cluster'):
                    name = f'{variant}-{mode}-{fold}{seed}'
                    lines = (RUN / name / 'steps.jsonl').read_bytes().splitlines()
                    require(len(lines) == 384, 'Missing acquisition records')
                    windows = [Counter() for _ in range(4)]
                    for j, line in enumerate(lines):
                        r = json.loads(line)
                        f, idx = r['frame'], r['indices']
                        windows[j // 96][ids[f, idx].tobytes(), masks[f, idx].tobytes()] += 1
                    tables.append(windows)
                require(tables[0] == tables[1], 'Different packed examples in matched windows')


def incidental(facts):
    """Find omitted targets that occur as normalized words in the other half's inputs."""
    from benchmark_eval.tasks import normalized
    from fastcycle.acquisition_data import frames

    texts = [
        {' ' + normalized(q) + ' ' for r in group for q in frames(r, True)}
        for group in (facts[:96], facts[96:])
    ]
    return {
        j
        for j, r in enumerate(facts)
        if any(' ' + normalized(r['answer']) + ' ' in q for q in texts[1 - j // 96])
    }


def shuffle_mean(counts):
    """Expected matches after uniformly permuting unique targets within each type and half."""
    return round(sum(counts[k] / n for k, n in HALF.items()), 4)


def diagnostic(data):
    """Count answer substitutions and check sensitivity to incidental mentions."""
    from benchmark_eval.tasks import normalized
    from fastcycle.study_acquisition import FACTS, combine, hits
    from fastcycle.study_compact import outputs
    from fastcycle.study_recall import baseline, fact_dev
    from tools.screen_report import pairs, read

    actual = read(RUN / 'results.json')
    require(actual == data['training'], 'Changed journal inventory')
    control = baseline()
    dev, _ = outputs(RUN / 'start/development.jsonl', 30, actual['start']['dev'])
    require(
        all(row['generated'] == control[j]['generated'] for row, j in zip(dev, fact_dev()[0], strict=True)),
        'Parent responses changed',
    )
    facts = read(FACTS)
    masked = incidental(facts)
    answers = [r['answer'] for r in facts]
    require(len(set(map(normalized, answers))) == 192, 'Ambiguous references')
    result = {}
    for kind in KINDS:
        full = []
        counts = {}
        sensitivity = {}
        for i in '12':
            success = []
            for fold in 'ab':
                name = f'{kind}-{fold}{i}'
                rows, _ = outputs(RUN / name / 'probe.jsonl', 768, actual[name]['probe'])
                marks = hits(rows, answers)
                success.append(marks)
                start = 0 if fold == 'a' else 96
                taught = {normalized(r['answer']): r['kind'] for r in facts[start : start + 96]}
                same_type = dict.fromkeys(HALF, 0)
                wrong = {'taught': 0, 'omitted': 0}
                for j, r in enumerate(rows[576:]):
                    predicted = normalized(r['generated'])
                    if r['stop_reason'] != 'complete' or predicted not in taught:
                        continue
                    exposed = start <= j < start + 96
                    if exposed and taught[predicted] == facts[j]['kind']:
                        same_type[facts[j]['kind']] += 1
                    if not marks['joint'][j]:
                        wrong['taught' if exposed else 'omitted'] += 1
                counts[fold + i] = dict(
                    taught=sum(marks['joint'][start : start + 96]),
                    omitted=sum(marks['joint'][:start] + marks['joint'][start + 96 :]),
                    other_answer=wrong,
                    same_type=same_type,
                    expected_if_shuffled=shuffle_mean(same_type),
                )
            full.append(combine(*success)['joint'])
            omitted = combine(*reversed(success))['joint']
            sensitivity[i] = pairs(
                *[[x for j, x in enumerate(side) if j not in masked] for side in (omitted, full[-1])]
            )
        result[kind] = dict(folds=counts, seed_overlap=pairs(*full), without_mentions=sensitivity)
    return result


def check_diagnostic(data, extra):
    require(set(extra) == set(KINDS), 'Missing diagnostic')
    for kind, v in extra.items():
        require(set(v['folds']) == {'a1', 'a2', 'b1', 'b2'}, 'Missing half')
        require(set(v['without_mentions']) == {'1', '2'}, 'Missing sensitivity result')
        for i in '12':
            d = data['scores'][kind + i]
            subset = v['without_mentions'][i]
            primary = data['paired'][kind + i + '_vs_omitted']
            check_pairs(
                subset,
                186,
                subset['both_correct'] + subset['control_only'],
                subset['both_correct'] + subset['candidate_only'],
            )
            require(all(subset[k] <= primary[k] for k in subset), 'Invalid sensitivity subset')
            rows = [v['folds'][fold + i] for fold in 'ab']
            for side in ('taught', 'omitted'):
                require(
                    all(0 <= r[side] <= 96 and 0 <= r['other_answer'][side] <= 96 - r[side] for r in rows)
                    and sum(r[side] for r in rows) == d[side]['joint'],
                    'Inconsistent diagnostic',
                )
            for row in rows:
                counts = row['same_type']
                require(
                    set(counts) == set(HALF)
                    and all(type(counts[k]) is int and 0 <= counts[k] <= n for k, n in HALF.items())
                    and row['taught'] <= sum(counts.values()) <= row['taught'] + row['other_answer']['taught']
                    and row['expected_if_shuffled'] == shuffle_mean(counts),
                    'Invalid shuffle expectation',
                )
            require(
                all(n <= sum(r['same_type'][k] for r in rows) for k, n in d['by_type'].items()),
                'Missing same-type match',
            )
        check_pairs(v['seed_overlap'], 192, *(data['scores'][kind + i]['taught']['joint'] for i in '12'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    raw = (REPORTS / 'aggregate.json').read_bytes()
    data = json.loads(raw)
    check(data)
    extra = json.loads((REPORTS / 'diagnostic.json').read_bytes())
    check_diagnostic(data, extra)
    print('Exposure, paired results, timings and crossover counts agree', flush=True)
    if args.replay:
        from fastcycle import acquisition_data as source
        from fastcycle.study_acquisition import FACTS

        cmd = [
            sys.executable,
            '-m',
            'fastcycle.supervised',
            'audit',
            '--study',
            'study_acquisition',
            '--run',
            str(RUN),
            '--plan-sha256',
            PLAN,
        ]
        require(subprocess.check_output(cmd, cwd=ROOT, timeout=420) == raw, 'Private audit mismatch')
        require(source.select() == json.loads(FACTS.read_bytes()), 'Cohort replay failed')
        verify_packed()
        require(diagnostic(data) == extra, 'Diagnostic drift')
        print('Reproduced source selection, every update and saved evaluation result')


if __name__ == '__main__':
    main()
