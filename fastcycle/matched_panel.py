"""One private MMLU sample from subjects unused by both prior comparisons."""

import json
from collections import Counter, defaultdict

from benchmark_eval.storage import sha
from benchmark_eval.tasks import normalized
from screening.prepare import DATA, need
from slm.artifacts import SPECIAL_TOKENS

from . import long_panel as source
from . import retired_external, retired_panels, retired_practice, support_panel
from .learning_data import quality
from .options import parse_options
from .replication_panel import body_key

SUBJECTS = (
    'abstract_algebra',
    'business_ethics',
    'college_physics',
    'econometrics',
    'electrical_engineering',
    'formal_logic',
    'global_facts',
    'high_school_mathematics',
    'high_school_physics',
    'jurisprudence',
    'logical_fallacies',
    'machine_learning',
    'management',
    'moral_scenarios',
    'professional_accounting',
    'professional_law',
    'public_relations',
    'us_foreign_policy',
)
QUOTA = 150
LIMIT = 128


def encode(tok, prompt):
    item = parse_options(prompt)
    if (
        not item
        or item.kind != 'display'
        or len(item.texts) != 4
        or quality(item)
        or any(t in prompt for t in SPECIAL_TOKENS)
    ):
        return None
    prefix = '<bos><question>\n' + prompt + '\n<answer>\n'
    ids = tok.encode(prefix).ids
    if len(ids) + LIMIT > 1024:
        return None
    pairs = []
    for text in item.texts:
        full = tok.encode(prefix + text + '<eos>').ids
        if full[: len(ids)] != ids or len(full) > 1024 or len(full) <= len(ids) + 1:
            return None
        pairs.append((ids, full[len(ids) :]))
    return pairs


def draw(tok, seed):
    import pyarrow.parquet as pq

    need(sha(source.SOURCE) == source.DIGEST, 'External source changed')
    need(
        len(set(SUBJECTS)) == 18 and set(SUBJECTS).isdisjoint(source.SUBJECTS + support_panel.SUBJECTS),
        'Subject reuse',
    )
    table = pq.read_table(source.SOURCE, columns=['subject', 'question', 'choices'])
    old = retired_external.exclusions()
    groups, prompts, bodies = retired_panels.exclusions()
    practice = retired_practice.exclusions()
    frame = []
    for i, r in enumerate(table.to_pylist()):
        if r['subject'] in SUBJECTS:
            p = source.question(r)
            if p:
                frame.append((i, r, p, normalized(r['question'])))
    spent = practice.blocked_groups((stem, p) for _, _, p, stem in frame)
    pool = defaultdict(list)
    index = defaultdict(set)
    for i, r, p, stem in frame:
        g = set(source.grams(r['question']))
        if (
            not g
            or stem in spent
            or stem in groups
            or normalized(p) in prompts
            or body_key(p) in bodies
            or not old.isdisjoint(source.grams(p))
            or not encode(tok, p)
        ):
            continue
        if parse_options(p).texts != tuple(' '.join(t.split()) for t in r['choices']):
            continue
        pool[r['subject']].append((i, p, stem, g))
        for gram in g:
            index[gram].add(i)
    blocked = set()
    counts = Counter()
    for name in ('records.jsonl', 'confirmation.jsonl'):
        with (DATA / name).open() as stream:
            for line in stream:
                row = json.loads(line)
                counts[row['split']] += 1
                for field in ('prompt', 'answer'):
                    for gram in source.grams(row[field]):
                        if gram in index:
                            blocked.update(index[gram])
    need(counts == source.SPLITS, 'Incomplete corpus exclusion scan')
    selected, by_subject = support_panel.sample(pool, blocked, seed, QUOTA)
    need(len(selected) >= 900 and len(by_subject) >= 15, 'Insufficient coverage, no redraw')
    return selected, dict(
        tasks=len(selected),
        by_subject=by_subject,
        scanned=dict(counts),
        eligible_before_overlap={s: len(rows) for s, rows in pool.items()},
        overlap=len(blocked),
    )
