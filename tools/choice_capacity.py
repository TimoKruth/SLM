"""Count upper bounds for eligible choice groups. No draw, key access or model scoring."""

import argparse
import json
from collections import Counter
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1] / 'reports/specialists-2026-12-31/capacity.json'


def bounds(table, quota):
    """Check that row accounting is exhaustive and bound the unique draw before sampling."""
    if type(quota) is not int or quota <= 0:
        raise ValueError('Invalid quota')
    total = sources = 0
    for name, row in table.items():
        counts = row['counts']
        n = row['groups']
        if (
            not name
            or set(counts) - {'eligible_rows', 'excluded', 'format_or_overlap', 'context'}
            or any(type(x) is not int or x < 0 for x in (*counts.values(), n, row['rows'], row['upper']))
            or sum(counts.values()) != row['rows']
            or n > counts.get('eligible_rows', 0)
            or bool(n) != bool(counts.get('eligible_rows'))
            or row['upper'] != min(n, quota)
        ):
            raise ValueError(f'Invalid row accounting for {name}')
        total += row['upper']
        sources += int(n > 0)
    return total, sources


def preflight(table, *, quota, minimum, min_sources):
    """Impossible draws fail here. Passing this check does not guarantee a feasible draw."""
    total, sources = bounds(table, quota)
    if total < minimum or sources < min_sources:
        raise ValueError(
            f'At most {total} groups across {sources} sources, need {minimum} across {min_sources}'
        )
    return total, sources


def capacity():
    from benchmark_eval.tasks import normalized
    from fastcycle import study_specialists as study
    from fastcycle.replication_panel import body_key
    from slm.artifacts import load_tokenizer

    sets = study.retired_panels.exclusions()
    pool, groups, prompts, bodies = study.evening_panel.screen()
    for held, later in zip((groups, prompts, bodies), sets, strict=True):
        held.update(later)
    sources = set()
    blocked = set()
    for _, item, row in study.included():
        sources.add(row['source'])
        blocked.add(study.first.key(item))
    tok = load_tokenizer(study.parent())
    table = {}
    for source in sorted(sources):
        counts = Counter()
        available = set()
        for row in pool.get(source, []):
            group = row['group']
            prompt = row['prompt']
            if group in groups or normalized(prompt) in prompts or body_key(prompt) in bodies:
                counts['excluded'] += 1
                continue
            item = study.parse_options(prompt)
            if (
                row['original_split'] != 'train'
                or not item
                or len(item.texts) not in study.specialist.SIZES
                or study.first.key(item) in blocked
            ):
                counts['format_or_overlap'] += 1
                continue
            encoded = study.encode_options(tok, item)
            if not encoded or len(encoded) > 512:
                counts['context'] += 1
                continue
            available.add(group)
            counts['eligible_rows'] += 1
        table[source] = dict(
            rows=len(pool.get(source, [])),
            counts=counts,
            groups=len(available),
            upper=min(study.RECIPE['quota'], len(available)),
        )
    upper, sources = bounds(table, study.RECIPE['quota'])
    return dict(by_source=table, upper=upper, sources=sources)


def verify(data):
    table = data['by_source']
    result = bounds(table, 200)
    if len(table) != 19 or result != (data['upper'], data['sources']) or result != (1447, 9):
        raise ValueError('Specialist capacity drift')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true', help='Repeat the private split scan')
    args = parser.parse_args()
    data = json.loads(REPORT.read_bytes())
    verify(data)
    if args.replay and capacity() != data:
        raise ValueError('Private scan mismatch')
    print('Verified upper bounds of 1,447 groups and nine sources. Ten sources required.')


if __name__ == '__main__':
    main()
