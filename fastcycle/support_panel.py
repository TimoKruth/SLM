"""Select previously unused subjects without exposing any answer to the sampling code."""

import json
import random
from collections import Counter, defaultdict

from benchmark_eval.storage import sha
from benchmark_eval.tasks import normalized
from screening.prepare import DATA, need
from slm.artifacts import load_tokenizer

from . import long_panel as source
from .learning_data import exclusions, quality
from .options import encode_options, parse_options
from .study_joint import parent

SUBJECTS = tuple(
    sorted(
        (
            'professional_psychology',
            'miscellaneous',
            'marketing',
            'nutrition',
            'high_school_us_history',
            'moral_disputes',
            'human_aging',
            'high_school_world_history',
            'high_school_european_history',
            'world_religions',
            'sociology',
            'international_law',
        )
    )
)


def sample(pool, blocked, seed, quota):
    rng = random.Random(seed)
    used = set()
    stems = set()
    selected = []
    counts = Counter()
    for subject in sorted(pool):
        rows = pool[subject].copy()
        rng.shuffle(rows)
        for i, p, stem, grams in rows:
            if i in blocked or stem in stems or not grams.isdisjoint(used):
                continue
            used.update(grams)
            stems.add(stem)
            selected.append((i, subject, p))
            counts[subject] += 1
            if counts[subject] == quota:
                break
    rng.shuffle(selected)
    return selected, dict(counts)


def draw(seed):
    import pyarrow.parquet as pq

    need(
        sha(source.SOURCE) == source.DIGEST and set(SUBJECTS).isdisjoint(source.SUBJECTS),
        'Wrong test population',
    )
    table = pq.read_table(source.SOURCE, columns=['subject', 'question', 'choices'])
    old = exclusions()
    tok = load_tokenizer(parent())
    pool = defaultdict(list)
    index = defaultdict(list)
    for i, r in enumerate(table.to_pylist()):
        if r['subject'] not in SUBJECTS:
            continue
        p = source.question(r)
        item = parse_options(p) if p else None
        g = set(source.grams(r['question']))
        if (
            not item
            or len(item.answers) != 4
            or item.texts != tuple(' '.join(t.split()) for t in r['choices'])
            or not g
            or not old.isdisjoint(g)
            or quality(item)
        ):
            continue
        e = encode_options(tok, item)
        if not e or len(e) > 384:
            continue
        pool[r['subject']].append((i, p, normalized(r['question']), g))
        for gram in g:
            index[gram].append(i)
    blocked = set()
    scanned = Counter()
    for filename in ('records.jsonl', 'confirmation.jsonl'):
        with (DATA / filename).open() as f:
            for line in f:
                r = json.loads(line)
                scanned[r['split']] += 1
                for gram in source.grams(r['prompt']):
                    if gram in index:
                        blocked.update(index[gram])
    need(scanned == source.SPLITS, 'Incomplete corpus exclusion scan')
    selected, counts = sample(pool, blocked, seed, 100)
    need(len(selected) >= 800 and len(counts) >= 10, 'Insufficient coverage. No redraw.')
    return selected, dict(
        sources=counts,
        available={k: len(v) for k, v in pool.items()},
        overlap=len(blocked),
        scanned=scanned,
        tasks=len(selected),
    )
