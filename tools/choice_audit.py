"""Reproduce the order and margin analysis from saved development logits only."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from tools.overnight_evidence import require

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'reports/learning-2026-12-30/merge.json'
OUT = ROOT / 'reports/choice-audit-2026-12-30/aggregate.json'
THRESHOLDS = (0.25, 1.0)


def bucket(margin):
    return 'narrow' if margin < THRESHOLDS[0] else 'medium' if margin < THRESHOLDS[1] else 'wide'


def counts(rows):
    return dict(
        items=len(rows),
        hits=sum(r['correct'] for r in rows),
        second=sum(r['second'] for r in rows),
        expected=sum(840 // r['n'] for r in rows),
    )


def summarize(rows):
    return {
        key: {value: counts([r for r in rows if r[key] == value]) for value in sorted({r[key] for r in rows})}
        for key in ('all', 'order', 'gap', 'size', 'category', 'combination', 'size_gap')
    }


def private_records():
    import numpy as np

    from benchmark_eval.storage import sha
    from benchmark_eval.tasks import legacy_scorer
    from fastcycle.choice_details import describe
    from fastcycle.options import parse_options
    from fastcycle.study_merge import development, partition
    from screening.policy import score

    source = json.loads(PARENT.read_bytes())
    ids, _, questions, _ = partition()
    dev = development()
    scorer = legacy_scorer()
    metadata = []
    for i, q in zip(ids, questions, strict=True):
        parsed = parse_options(q)
        marks = [
            score(dev[i][0], 'original', dict(text=answer, tokens=1, stop='complete'), scorer)['correct']
            for answer in parsed.answers
        ]
        require(sum(marks) == 1, 'Ambiguous support')
        metadata.append((dev[i][0]['source'], parsed.kind, len(marks), marks.index(1)))
    for name in ('shared', 'raw', 'all'):
        path = ROOT / 'runs/merge-2026-12-30' / name / 'scores.npy'
        require(sha(path) == source['models'][name]['scores'], 'Changed scores')
        table = np.load(path, allow_pickle=False)
        records = []
        for (origin, kind, n, target), scores in zip(metadata, table, strict=True):
            info = describe(scores[:2, :n].tolist(), n)
            gap = bucket(info['margin'])
            order = 'agree' if info['order_agrees'] else 'disagree'
            records.append(
                dict(
                    all='total',
                    source=origin,
                    margin=info['margin'],
                    category=kind,
                    size=str(n),
                    n=n,
                    order=order,
                    gap=gap,
                    combination=order + '-' + gap,
                    size_gap=str(n) + '-' + gap,
                    correct=info['selected'] == target,
                    second=info['runner_up'] == target,
                )
            )
        yield name, records


def replay():
    from benchmark_eval.storage import sha

    stats = {name: summarize(records) for name, records in private_records()}
    return dict(parent=sha(PARENT), thresholds=list(THRESHOLDS), expectation_denominator=840, models=stats)


def check(summary):
    raw = PARENT.read_bytes()
    source = json.loads(raw)
    require(
        summary['parent'] == hashlib.sha256(raw).hexdigest()
        and summary['expectation_denominator'] == 840
        and summary['thresholds'] == list(THRESHOLDS)
        and set(summary['models']) == {'shared', 'raw', 'all'},
        'Provenance drift',
    )
    for name, groups in summary['models'].items():
        total = groups['all']['total']
        require(
            total['items'] == 723
            and total['hits'] == source['metrics'][name + '-dual']['by_route']['option']['correct'],
            'Changed score',
        )
        require(
            set(groups) == {'all', 'order', 'gap', 'size', 'category', 'combination', 'size_gap'},
            'Missing group',
        )
        for table in groups.values():
            sums = Counter()
            for v in table.values():
                require(
                    set(v) == {'items', 'hits', 'second', 'expected'}
                    and all(type(n) is int and n >= 0 for n in v.values())
                    and v['hits'] + v['second'] <= v['items']
                    and 105 * v['items'] <= v['expected'] <= 420 * v['items'],
                    'Invalid counts',
                )
                sums.update(v)
            require(sums == total, 'Inconsistent totals')
        for size, v in groups['size'].items():
            require(2 <= int(size) <= 8 and v['expected'] * int(size) == 840 * v['items'], 'Bad choice count')
        for dimension, table in [
            ('order', 'combination'),
            ('gap', 'combination'),
            ('size', 'size_gap'),
            ('gap', 'size_gap'),
        ]:
            for k, expected in groups[dimension].items():
                actual = Counter()
                for pair, v in groups[table].items():
                    if k in pair.split('-'):
                        actual.update(v)
                require(actual == expected, 'Invalid intersection')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    saved = json.loads(OUT.read_bytes())
    check(saved)
    if args.replay:
        require(replay() == saved, 'Replay mismatch')
    print('Choice margin, order and denominator checks passed')


if __name__ == '__main__':
    main()
