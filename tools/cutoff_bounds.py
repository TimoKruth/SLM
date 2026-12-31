"""Bound the effect of replacing length-limited outputs using published counts only."""

import argparse
import json

from .day_evidence import check_neighbors, check_weighting
from .overnight_evidence import ROOT, require

DESTINATION = ROOT / 'reports/cutoffs-2026-12-31/bounds.json'


def bounds(row):
    """For one half, only a cutoff can change. Four hits are needed per pair."""
    total, correct, stops, pairs = (row[k] for k in ('tasks', 'correct', 'cutoffs', 'pairs'))
    require(
        all(type(n) is int and n >= 0 for n in (total, correct, stops, pairs))
        and total > 0
        and total % 4 == 0
        and correct + stops <= total
        and 4 * pairs <= correct <= 3 * (total // 4) + pairs,
        'Impossible counts',
    )
    return dict(correct=(correct, correct + stops), pairs=(pairs, min(pairs + stops, (correct + stops) // 4)))


def contrast(metrics, seed, form):
    halves = {
        kind: [bounds(metrics[f'{kind}-{fold}{seed}']['taught'][form]) for fold in 'ab']
        for kind in ('base', 'both')
    }
    result = {}
    for key in ('correct', 'pairs'):
        base, both = [[sum(h[key][i] for h in halves[kind]) for i in (0, 1)] for kind in ('base', 'both')]
        result[key] = dict(observed=both[0] - base[0], lower=both[0] - base[1], upper=both[1] - base[0])
    return result


def summarize():
    summary = {}
    for study, validate, start in [
        ('weighting', check_weighting, 311251),
        ('neighbors', check_neighbors, 311261),
    ]:
        path = ROOT / f'reports/{study}-2026-12-31/aggregate.json'
        data = json.loads(path.read_bytes())
        validate(data)
        summary[study] = {
            str(start + i): {
                form: contrast(data['metrics'], i + 1, form) for form in ('seen', 'new', 'changed')
            }
            for i in range(6)
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--print', action='store_true', help='Print the reconstructed summary')
    args = parser.parse_args()
    text = json.dumps(summarize(), sort_keys=True, indent=2, allow_nan=False)
    if args.print:
        print(text)
    else:
        require(DESTINATION.read_text() == text + '\n', 'Cutoff bounds differ from published evidence')
        print('Verified cutoff bounds for all six seeds, both practice cohorts and all three forms')


if __name__ == '__main__':
    main()
