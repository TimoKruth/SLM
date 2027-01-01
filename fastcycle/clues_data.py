"""Form a closed-book training cohort without using model output to select clues."""

import json
import random
from collections import Counter, defaultdict

import numpy as np

from benchmark_eval.tasks import normalized
from screening.prepare import DATA, encode, need

from . import retired_matched, retired_panels, retired_practice
from .acquisition_data import previous
from .adapter_panel import SPLITS
from .align_data import loss_mask
from .learning_data import FACT_HEADER
from .replication_panel import body_key
from .scratch_data import excluded

SIZE, BATCH, WIDTH, PASSES = 128, 8, 64, 32
KINDS = ('repeat', 'vary', 'curate', 'balance')
SEEDS = [27010101, 27010102, 27010103]
STOPWORDS = set(
    'what which when where name have were with from that this their these those whom whose into also first does about known called'.split()
)


def key(s):
    return ' '.join(retired_practice.tokens(s))


def content(prompt):
    return {w for w in key(prompt.removeprefix(FACT_HEADER)).split() if len(w) >= 4 and w not in STOPWORDS}


def partner(prompts):
    anchor, other, alternative = map(content, prompts)
    return 2 if len(alternative - anchor) > len(other - anchor) else 1


def prompt_ids(tok, prompt):
    return tok.encode('<bos><question>\n' + prompt + '\n<answer>\n').ids


def eligible(tok, r):
    p, a = r['prompt'], r['answer']
    if not key(a) or a != a.strip() or '\n' in a or len(tok.encode(a).ids) > 8:
        return 'target'
    if r['source'] == 'triviaqa':
        q = p.removeprefix(FACT_HEADER)
        if q == p or not q.endswith('?') or q.count('?') != 1 or '\n' in q or not content(p):
            return 'format'
        if ' ' + key(a) + ' ' in ' ' + key(q) + ' ':
            return 'copy'
    elif not body_key(p):
        return 'passage'
    ids = encode(tok, p, a)
    prefix = prompt_ids(tok, p)
    if len(prefix) > 256 or (r['split'] == 'train' and len(ids) > WIDTH):
        return 'width'
    if 0 in ids or ids != prefix + tok.encode(a).ids + [tok.token_to_id('<eos>')] + tok.encode('\n').ids:
        return 'boundary'
    if any(ids.count(tok.token_to_id(s)) != 1 for s in ('<bos>', '<question>', '<answer>', '<eos>')):
        return 'markers'
    return ''


def records(filename):
    with (DATA / filename).open() as stream:
        for line in stream:
            r = json.loads(line)
            need(r['original_split'] == 'train', 'Invalid provenance')
            yield r


def inventory(tok):
    retired = retired_panels.exclusions()
    groups, prompts, bodies = retired
    old, answers = previous(tok)
    prompts.update(old)
    counts = Counter()
    for r in records('confirmation.jsonl'):
        need(r['split'] == 'confirmation', 'Invalid holdout')
        counts['confirmation'] += 1
        groups.add(r['group'])
        prompts.add(normalized(r['prompt']))
        if b := body_key(r['prompt']):
            bodies.add(b)
    # Index every sibling and split before filtering or sampling individual examples.
    frame = []
    seen = defaultdict(set)
    partitions = defaultdict(set)

    def scan():
        for r in records('records.jsonl'):
            s, p, g = r['split'], r['prompt'], r['group']
            counts[s] += 1
            if r['source'] == 'triviaqa' or (r['source'] == 'sciq' and s == 'dev'):
                frame.append(r)
                seen[key(p)].add(key(r['answer']))
            if s == 'dev' or r['source'] == 'triviaqa':
                partitions['group', g].add(s)
                partitions['prompt', normalized(p)].add(s)
            if b := body_key(p):
                partitions['body', b].add(s)
            yield r

    blocked = excluded(scan(), retired, retired_matched.exclusions(), retired_practice.exclusions())
    need(counts == SPLITS, 'Incomplete scan')
    # Catch cross-source prompt/group collisions with development too.
    for r in records('records.jsonl'):
        if r['split'] == 'train' and r['source'] != 'triviaqa':
            for k in (('group', r['group']), ('prompt', normalized(r['prompt']))):
                if k in partitions:
                    partitions[k].add('train')
    removed = Counter()
    pool = defaultdict(list)
    dev = defaultdict(list)
    old_answers = set(map(key, answers))
    unique = set()
    for r in frame:
        p, g, a = r['prompt'], r['group'], r['answer']
        k = key(p)
        if g in blocked or key(a) in old_answers:
            removed['prior_or_blocked'] += 1
        elif any(
            len(partitions.get(field, ())) > 1
            for field in (('group', g), ('prompt', normalized(p)), ('body', body_key(p)))
        ):
            removed['cross_split'] += 1
        elif len(seen[k]) > 1 or k in unique:
            removed['conflict_or_duplicate'] += 1
        elif reason := eligible(tok, r):
            removed[reason] += 1
        else:
            unique.add(k)
            (pool[a] if r['split'] == 'train' else dev[r['source']]).append(r)
    return pool, dev, dict(scanned=counts, candidates=len(frame), removed=removed, eligible=len(unique))


def draw(tok):
    pool, dev, coverage = inventory(tok)
    rng = random.Random(27010100)
    selected = []
    used = set()
    answers = set()
    keys = sorted(pool)
    rng.shuffle(keys)
    for a in keys:
        if key(a) in answers:
            continue
        choices = {}
        rng.shuffle(pool[a])
        for r in pool[a]:
            if r['group'] not in used:
                choices.setdefault(r['group'], r['prompt'])
        if len(choices) < 4:
            continue
        gs = list(choices)[:4]
        selected.append(dict(groups=gs, prompts=[choices[g] for g in gs], answer=a))
        answers.add(key(a))
        used.update(gs)
        if len(selected) == SIZE:
            break
    need(len(selected) == SIZE, 'Insufficient independent sets')
    train = [dict(prompts=r['prompts'][:3], answer=r['answer']) for r in selected]
    tests = {
        k: [(r['prompts'][i], r['answer']) for r in selected] for k, i in [('anchor', 0), ('reserved', 3)]
    }
    retire = [(g, p) for r in selected for g, p in zip(r['groups'], r['prompts'], strict=True)]
    passages = set()
    for source in ('triviaqa', 'sciq'):
        rng.shuffle(dev[source])
        tests[source] = []
        for r in dev[source]:
            p, g, a = r['prompt'], r['group'], r['answer']
            b = body_key(p)
            if g in used or key(a) in answers or b in passages:
                continue
            used.add(g)
            if b:
                passages.add(b)
            retire.append((g, p))
            tests[source].append((p, a))
            if len(tests[source]) == SIZE:
                break
        need(len(tests[source]) >= 32, 'Insufficient development controls')
    requests = [p for panel in tests.values() for p, _ in panel]
    labels = [a for panel in tests.values() for _, a in panel]
    need(len(used) == len(retire) == len({key(p) for _, p in retire}), 'Draw overlap')
    coverage.update(
        sets=len(train),
        changed_partners=sum(partner(r['prompts']) == 2 for r in train),
        counts={k: len(v) for k, v in tests.items()},
        retired=len(retire),
    )
    return dict(training=train, requests=requests, labels=labels, retire=retire), coverage


def pack(tok, rows):
    ids = np.zeros((SIZE * 3, WIDTH), dtype=np.int32)
    mask = np.zeros_like(ids)
    need(len(rows) == SIZE, 'Wrong cohort size')
    for i, r in enumerate(rows):
        need(len(r['prompts']) == 3, 'Invalid training candidates')
        for j, p in enumerate(r['prompts']):
            x = encode(tok, p, r['answer'])
            ids[3 * i + j, : len(x)] = x
            mask[3 * i + j, : len(x)] = loss_mask(x, tok)
    return ids, mask


def schedule(rows, kind, seed):
    need(kind in KINDS and seed in SEEDS and len(rows) == SIZE, 'Wrong schedule')
    rng = random.Random(seed)
    picks = [partner(r['prompts']) if kind in ('curate', 'balance') else int(kind == 'vary') for r in rows]
    for epoch in range(PASSES):
        order = rng.sample(range(SIZE), SIZE)
        for start in range(0, SIZE, BATCH):
            yield [3 * i + (picks[i] if epoch % 2 else 0) for i in order[start : start + BATCH]]


def targets(ids, mask, balanced):
    from .align_worker import pack_targets

    pos, y, weight = pack_targets(ids, mask)
    if balanced:
        active = mask[:, 1:].astype(np.float32)
        need(np.all(active.sum(axis=1) >= 2), 'Missing answer or EOS')
        first = active.argmax(axis=1)
        last = active.shape[1] - 1 - active[:, ::-1].argmax(axis=1)
        active[np.arange(len(ids)), first] *= 2
        active[np.arange(len(ids)), last] *= 2
        active /= active.sum(axis=1, keepdims=True)
        weight *= active.ravel()[pos]
    return pos, y, weight
