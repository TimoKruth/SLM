"""Small position-independent conditional ranker for visible answer sets."""

import math
import re
from collections import Counter
from zlib import crc32

import numpy as np

from screening.prepare import need

WIDTH = 1 << 20
WORDS = re.compile(r"[\w']+")
NEGATIVE = set("not isn't no neither never cannot without except false least unlikely".split())
STOP = set(
    'the an and or all this what which that why how is was were of to in on for by are be has had will with from as'.split()
)


def tokens(s):
    return WORDS.findall(s.casefold())


def phrases(words):
    return [*words, *(a + '_' + b for a, b in zip(words, words[1:]))]


def bin_ratio(a, b):
    return int(5 * a / max(1, b))


def features(parsed):
    """Construct sparse rows in *input* order. No task metadata or reference argument."""
    stem = parsed.stem.split('\n\n', 1)[-1]
    context = set(tokens(stem))
    parts = re.split(r'\n+|(?i:hypothesis|question|sentence 2):\s*', stem)
    q = tokens(parts[-1]) or tokens(stem)
    before = set(tokens(' '.join(parts[:-1])))
    key = [w for w in dict.fromkeys(q) if len(w) > 1 and w not in STOP][:12]
    options = [tokens(t) for t in parsed.texts]
    lengths = [len(v) for v in options]
    common = Counter(w for ws in options for w in set(ws))
    header = parsed.stem.split('\n\n', 1)[0].casefold()[:70]
    kind = parsed.kind + ':' + str(len(options))
    negative = int(bool(NEGATIVE.intersection(q)))
    label = parsed.kind in ('boolean', 'entailment')
    for ws, text in zip(options, parsed.texts, strict=True):
        row = Counter()

        def add(family, values, scale=1.0):
            if not values:
                return
            mass = scale / math.sqrt(len(values))
            prefix = family.encode() + b'\0'
            for v in values:
                code = crc32(prefix + v.encode())
                row[code % WIDTH] += mass if code & (1 << 31) else -mass

        if label:
            identity = text.casefold()
            name = header + '|' + identity
            cues = [
                'bias',
                f'neg={negative}',
                f'negchange={bool(NEGATIVE & before) != bool(NEGATIVE.intersection(q))}',
                f'overlap={bin_ratio(len(before.intersection(q)), len(set(q)))}',
                f'reverse={bin_ratio(len(before.intersection(q)), len(before))}',
                f'length={int(math.log2(1 + len(q)))}',
                f'new={min(6, len(set(q) - before))}',
                f'count={len(parts)}',
            ]
            add(name, cues)
            add(identity, cues)
            add('query:' + identity, phrases(q[-48:]))
            add(name + ':query', phrases(q[-48:]))
            add('mismatch:' + identity, sorted(set(q) - before))
        else:
            distinct = set(ws)
            rare = [w for w in dict.fromkeys(ws) if common[w] == 1 and w not in STOP][:10]
            cues = [
                f'n={min(len(ws), 12)}',
                f'long={len(ws) == max(lengths)}',
                f'short={len(ws) == min(lengths)}',
                f'overlap={bin_ratio(len(context & distinct), len(distinct))}',
                f'query={bin_ratio(len(set(q) & distinct), len(distinct))}',
                f'neg={bool(distinct & NEGATIVE)}',
                f'novel={min(6, len(distinct - context))}',
                f'shared={bin_ratio(sum(common[w] > 1 for w in distinct), len(distinct))}',
                f'number={text.strip().isdigit()}',
                f'period={text.endswith(".")}',
                f'upper={text[0].isupper()}',
                f'whole={text.casefold() in stem.casefold()}',
            ]
            add('shape:' + kind, cues)
            add('shape:' + header + str(negative), cues)
            add('answer', phrases(ws))
            add('answer:' + kind, phrases(ws))
            add('match:' + kind, sorted(distinct & context))
            add('pair', [u + '|' + v for u in key for v in rare], 2.0)
            add('type', [u + '|' + v for u in q[:2] for v in rare])
        yield np.fromiter(row, dtype=np.int32), np.fromiter(row.values(), dtype=np.float64)


def pack(items):
    counts = np.asarray([len(rows) for rows, _ in items])
    starts = np.cumsum(counts) - counts
    gold = starts + np.asarray([target for _, target in items])
    need(np.all((starts <= gold) & (gold < starts + counts)), 'Invalid label')
    rows = [r for choices, _ in items for r in choices]
    sizes = np.asarray([len(ix) for ix, _ in rows])
    need(np.all(sizes > 0) and np.all(counts >= 2), 'Empty feature row or answer set')
    indices = np.concatenate([ix for ix, _ in rows])
    values = np.concatenate([x for _, x in rows])
    return counts, starts, gold, sizes, indices, values


def gradient(weights, items):
    counts, starts, gold, sizes, indices, values = pack(items)
    logits = np.add.reduceat(weights[indices] * values, np.cumsum(sizes) - sizes)
    logits -= np.repeat(np.maximum.reduceat(logits, starts), counts)
    exp = np.exp(logits)
    sums = np.add.reduceat(exp, starts)
    loss = np.log(sums) - logits[gold]
    errors = exp / np.repeat(sums, counts)
    errors[gold] -= 1
    unique, inverse = np.unique(indices, return_inverse=True)
    grad = np.bincount(inverse, weights=values * np.repeat(errors, sizes))
    return unique, grad, float(loss.mean())


def update(weights, accumulator, items, rate):
    indices, grad, loss = gradient(weights, items)
    need(math.isfinite(loss) and np.isfinite(grad).all(), 'Bad lexical gradient')
    accumulator[indices] += grad * grad
    weights[indices] -= rate * grad / np.sqrt(accumulator[indices])
    return loss


def predict(weights, parsed):
    return np.array([np.sum(weights[ix] * values) for ix, values in features(parsed)])


def decisions(dual, lexical):
    a, b = np.asarray(dual, dtype=np.float64)
    x = np.asarray(lexical, dtype=np.float64)
    need(
        x.ndim == 1 and len(x) >= 2 and a.shape == b.shape == x.shape and np.isfinite([a, b, x]).all(),
        'Invalid lexical scores',
    )
    base = (a + b) / 2
    return {
        k: int(logits.argmax())
        for k, logits in [('control', base), ('lexical', x), ('half', base + x / 2), ('full', base + x)]
    }
