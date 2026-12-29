"""Generate reproducible problem pairs without consulting a model or its training corpus."""

import random
from collections import Counter, defaultdict
from itertools import combinations

from benchmark_eval.tasks import extract, number
from screening.prepare import need

SEED = 20261229
LIMIT = 32
SYMBOL = dict(add='+', subtract='-', multiply='*', divide='/')
STORY = {
    'add': 'A box holds {x} red beads and {y} blue beads. How many beads are in the box?',
    'subtract': 'A box held {x} beads. Sam removed {y} beads. How many beads remain?',
    'multiply': 'There are {x} boxes with {y} beads in each box. How many beads are there in total?',
    'divide': 'Sam shares {x} beads equally among {y} boxes. How many beads go in each box?',
}
FORMATS = ('equation', 'story')


def facts(op):
    for x in range(2, 145 if op == 'divide' else 25):
        for y in range(2, 25):
            if op == 'divide' and x % y:
                continue
            result = {'add': x + y, 'subtract': x - y, 'multiply': x * y, 'divide': x // y}[op]
            if 2 <= result <= 144 and result not in (x, y):
                yield (x, y, result)


def inverse(op, x, y, result):
    return {
        'add': result - y == x,
        'subtract': result + y == x,
        'multiply': divmod(result, y) == (x, 0),
        'divide': result * y == x,
    }[op]


def problems():
    rng = random.Random(SEED)
    for op in SYMBOL:
        seen = set()
        for changed in (0, 1):
            groups = defaultdict(list)
            for fact in facts(op):
                groups[fact[1 - changed], len(str(fact[changed]))].append(fact)
            candidates = [pair for group in groups.values() for pair in combinations(group, 2)]
            rng.shuffle(candidates)
            selected = 0
            for pair in candidates:
                keys = {tuple(sorted(f[:2])) if op in ('add', 'multiply') else f[:2] for f in pair}
                if keys & seen:
                    continue
                seen.update(keys)
                left, right = sorted(pair, key=lambda f: f[2], reverse=bool(selected % 2))
                need(left[2] != right[2] and all(inverse(op, *f) for f in pair), 'Invalid arithmetic')
                yield f'{op}-{changed}-{selected:02d}', op, (left, right)
                selected += 1
                if selected == 16:
                    break
            need(selected == 16, 'Insufficient unique pairs')


def prompt(op, style, x, y):
    if style == 'equation':
        body = f'What is {x} {SYMBOL[op]} {y}?'
    elif style == 'story':
        body = STORY[op].format(x=x, y=y)
    else:
        raise ValueError('Unknown format')
    return 'Solve this math problem.\n\n' + body + '\n\nGive only the final number.'


def suite():
    tasks = []
    for key, op, pair in problems():
        for style in FORMATS:
            for i, (x, y, _) in enumerate(pair):
                tasks.append(
                    dict(id=f'{key}-{style}-{i}', source=op, kind='external', prompt=prompt(op, style, x, y))
                )
    need(len({t['prompt'] for t in tasks}) == len(tasks) == 512, 'Duplicate questions')
    random.Random(SEED + 1).shuffle(tasks)
    return tasks


def parse(row):
    """Count only complete, unambiguous numeric answers. A partial prefix cannot earn credit."""
    n = row['generated_tokens']
    need(type(n) is int and 0 <= n <= LIMIT, 'Invalid output length')
    need(row['stop_reason'] == ('output_limit' if n == LIMIT else 'eos'), 'Invalid stop reason')
    if n == LIMIT:
        return None
    value = extract(row['text'])
    return number(value) if value else None


def summarize(rows):
    expected = suite()
    answers = {}
    for task, row in zip(expected, rows, strict=True):
        need((row['source'], row['id']) == (task['source'], task['id']), 'Question identity mismatch')
        answers[task['id']] = (parse(row), row['generated_tokens'])
    outcomes = {}
    by_format = defaultdict(Counter)
    by_operation = defaultdict(Counter)
    cells = defaultdict(Counter)
    totals = Counter()
    for key, op, pair in problems():
        for style in FORMATS:
            (a, n), (b, m) = [answers[f'{key}-{style}-{i}'] for i in range(2)]
            x, y = [f[2] for f in pair]
            numeric = a is not None and b is not None
            correct = int(a == x) + int(b == y)
            data = dict(
                pairs=1,
                items=2,
                correct=correct,
                both=int(correct == 2),
                one=int(correct == 1),
                neither=int(correct == 0),
                numeric=int(a is not None) + int(b is not None),
                both_numeric=int(numeric),
                unchanged=int(numeric and a == b),
                changed=int(numeric and a != b),
                direction=int(numeric and ((a < b and x < y) or (a > b and x > y))),
                cutoffs=int(n == LIMIT) + int(m == LIMIT),
                tokens=n + m,
                short_misses=int(n <= 2 and a != x) + int(m <= 2 and b != y),
            )
            outcomes[key, style] = correct == 2
            for dest in (totals, by_format[style], by_operation[op], cells[op + '_' + style]):
                dest.update(data)
    joint = sum(all(outcomes[key, s] for s in FORMATS) for key, _, _ in problems())
    return dict(
        totals=totals,
        by_format=by_format,
        by_operation=by_operation,
        by_cell=cells,
        correct_in_both_formats=joint,
    ), outcomes


def controls():
    keys = {}
    for key, op, pair in problems():
        for style in FORMATS:
            for i, (_, _, v) in enumerate(pair):
                keys[f'{key}-{style}-{i}'] = v
    # Deliberately favor the constant control by choosing the suite's most frequent target.
    counts = Counter(keys.values())
    constant = min(counts, key=lambda k: (-counts[k], k))
    result = {}
    for name in ('constant', 'oracle'):
        rows = [
            dict(
                id=t['id'],
                source=t['source'],
                text=str(constant if name == 'constant' else keys[t['id']]),
                generated_tokens=1,
                stop_reason='eos',
            )
            for t in suite()
        ]
        metrics, _ = summarize(rows)
        result[name] = {k: metrics['totals'][k] for k in ('items', 'correct', 'pairs', 'both')}
    need(result['constant']['both'] == 0 and result['oracle']['both'] == 256, 'Control failed')
    return result
