"""Exploratory analysis of input-number matches on audited arithmetic responses."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from arithmetic.campaign import audit
from arithmetic.suite import FORMATS, parse, problems
from screening.prepare import need


def matches(data, digest):
    need(hashlib.sha256(data).hexdigest() == digest, 'Journal changed after audit')
    rows = [json.loads(line) for line in data.splitlines()]
    values = {row['id']: parse(row) for row in rows}
    need(len(values) == len(rows) == 512, 'Incomplete or duplicate answers')
    results = {}
    for style in FORMATS:
        counts = Counter(items=0, numeric=0, matches_either=0, matches_both=0)
        for key, _, pair in problems():
            for i, (x, y, _) in enumerate(pair):
                answer = values[f'{key}-{style}-{i}']
                counts.update(
                    items=1,
                    numeric=int(answer is not None),
                    matches_either=int(answer in (x, y)),
                    matches_both=int(answer == x == y),
                )
        results[style] = counts
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    evidence = audit(run, args.plan_sha256)
    result = {}
    for arm, metrics in evidence['arms'].items():
        result[arm] = matches((run / arm / 'responses.jsonl').read_bytes(), metrics['journal_sha256'])
        need(
            sum(v['numeric'] for v in result[arm].values()) == metrics['totals']['numeric'], 'Count mismatch'
        )
    print(json.dumps(dict(plan_sha256=args.plan_sha256, exploratory=result), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
