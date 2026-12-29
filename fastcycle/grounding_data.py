"""Form same-passage pairs from Fresh47 and verify the source of each positive."""

import json
import random
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from benchmark_eval.storage import write
from benchmark_eval.tasks import load_tasks, normalized
from screening.prepare import DATA, DEV, UPDATES, Sampler, encode, fingerprint, need
from slm.artifacts import load_tokenizer
from slm.breadth import BENCHMARK47_FAMILIES, sampling_weights

from .study_transfer import parent

SEED = 20261231
TRAIN_SOURCES = ('squad', 'drop', 'ropes', 'tydiqa')
DEV_SOURCES = ('drop', 'tydiqa', 'quoref')
WIDTH = 256
BATCH = 8


def eligible(row):
    body, sep, q = row['prompt'].rpartition('Question: ')
    a = row['answer']
    if (
        not sep
        or not q.strip()
        or not a.strip()
        or '\n' in a
        or a != a.strip()
        or a not in body.split('\n\n', 1)[-1]
    ):
        return None
    return body


def candidates(records, tok, limit):
    # Reject ambiguous prompts and pairs with identical or nested answers.
    refs = defaultdict(set)
    for r in records:
        refs[normalized(r['prompt'])].add(normalized(r['answer']))
    clean = [r for r in records if len(refs[normalized(r['prompt'])]) == 1]
    for left, right in combinations(clean, 2):
        a, b = [normalized(r['answer']) for r in (left, right)]
        if a in b or b in a or left['original_id'] == right['original_id']:
            continue
        if any(len(tok.encode(r['answer']).ids) > 32 for r in (left, right)):
            continue
        if all(
            len(encode(tok, q['prompt'], r['answer'])) <= limit for q in (left, right) for r in (left, right)
        ):
            yield left, right


def choose(pool, sources, quota, tok, limit, rng):
    selected = []
    used = set()
    for src in sources:
        groups = list(pool[src].values())
        rng.shuffle(groups)
        count = 0
        for records in groups:
            if len(records) < 2 or any(r['group'] in used for r in records):
                continue
            rng.shuffle(records)
            pair = next(candidates(records, tok, limit), None)
            if pair is None:
                continue
            selected.append(pair)
            used.update(r['group'] for r in pair)
            count += 1
            if count == quota:
                break
    rng.shuffle(selected)
    return selected


def replay_draws(s):
    expected = sampling_weights(s.names, families=BENCHMARK47_FAMILIES)
    need(np.allclose(s.probs, [expected[n] for n in s.names]), 'Replay distribution changed')
    pools = {src: np.flatnonzero(idx[:, 1] <= WIDTH) for src, idx in s.indices.items()}
    for src in s.rng.choice(s.names, 4 * UPDATES, p=s.probs).tolist():
        yield src, int(s.rng.choice(pools[src]))


def collect(draws):
    selected = set(draws)
    excluded = {t['legacy']['group'] for t in load_tasks(DEV)}
    seen = Counter()
    pools = {s: defaultdict(lambda: defaultdict(list)) for s in ('train', 'dev')}
    replay = {}
    held_groups = set()
    held_pairs = set()
    train_bodies = set()
    for filename in ('confirmation.jsonl', 'records.jsonl'):
        with (DATA / filename).open() as stream:
            for line in stream:
                row = json.loads(line)
                src, split = row['source'], row['split']
                if split != 'train':
                    held_groups.add(row['group'])
                    held_pairs.add(fingerprint(row['prompt'], row['answer']))
                    if split != 'dev' or src not in DEV_SOURCES or row['group'] in excluded:
                        continue
                else:
                    need(filename == 'records.jsonl' and row['original_split'] == 'train', 'Wrong split')
                    key = (src, seen[src])
                    seen[src] += 1
                    if key in selected:
                        replay[key] = row
                    if src not in set(TRAIN_SOURCES + DEV_SOURCES):
                        continue
                    train_bodies.add(normalized(row['prompt'].rpartition('Question: ')[0]))
                    if src not in TRAIN_SOURCES:
                        continue
                body = eligible(row)
                if body:
                    pools[split][src][body].append(row)
    need(len(replay) == len(selected) and sum(seen.values()) == 2343583, 'Missing records')
    for passages in pools['dev'].values():
        for body in list(passages):
            if normalized(body) in train_bodies:
                del passages[body]
    return pools, replay, held_groups, held_pairs


def build(run):
    tok = load_tokenizer(parent())
    sampler = Sampler(DATA, 'train', SEED)
    draws = list(replay_draws(sampler))
    pools, replay, held_groups, held_pairs = collect(draws)
    train = choose(pools['train'], TRAIN_SOURCES, 250, tok, WIDTH, random.Random(SEED))
    dev = choose(pools['dev'], DEV_SOURCES, 100, tok, 955, random.Random(SEED + 1))
    need(len(train) == UPDATES and len(dev) >= 100, 'Insufficient paired passages')
    data = np.zeros((2, UPDATES, BATCH, WIDTH), dtype=np.uint16)
    replay_counts = Counter(src for src, _ in draws)
    need(len(replay_counts) == 47, 'Missing replay sources')
    answer_id = tok.token_to_id('<answer>')
    groups = set()
    positive = set()
    for step, (left, right) in enumerate(train):
        items = [left, right, left, right] + [replay[key] for key in draws[4 * step : 4 * step + 4]]
        for j, r in enumerate(items):
            answer = (right if j == 2 else left if j == 3 else r)['answer']
            pair = fingerprint(r['prompt'], answer)
            need(
                r['split'] == r['original_split'] == 'train'
                and r['group'] not in held_groups
                and pair not in held_pairs,
                'Holdout overlap',
            )
            ids = encode(tok, r['prompt'], answer)
            if j not in (2, 3):
                groups.add(r['group'])
                positive.add(pair)
            if j >= 4:
                src, index = draws[4 * step + j - 4]
                off, n = sampler.indices[src][index]
                need(ids == sampler.tokens[src][off : off + n].tolist(), 'Replay index mismatch')
            first = ids.index(answer_id) + 2
            need(
                first < len(ids) - 2 and len(ids) <= WIDTH and ids[-2] == 2 and ids.count(answer_id) == 1,
                'Bad boundary',
            )
            data[0, step, j, : len(ids)] = ids
            data[1, step, j, first : len(ids) - 1] = 1
    np.save(run / 'batches.npy', data, allow_pickle=False)
    requests = []
    keys = []
    rng = random.Random(SEED + 2)
    for left, right in dev:
        order = rng.randrange(2)
        options = [left['answer'], right['answer']]
        if order:
            options.reverse()
        prompts = [left['prompt'], right['prompt']]
        for prompt in prompts:
            prefix = tok.encode('<bos><question>\n' + prompt + '\n<answer>\n').ids
            need(
                len(prefix) + 64 <= 1024
                and all(encode(tok, prompt, a)[: len(prefix)] == prefix for a in options),
                'Prefix mismatch',
            )
        requests.append(dict(prompts=prompts, options=options))
        keys.append(dict(source=left['source'], order=order))
    write(run / 'pairs.json', requests)
    write(run / 'keys.json', keys)
    return dict(
        train_pairs=Counter(a['source'] for a, _ in train),
        development_pairs=Counter(k['source'] for k in keys),
        replay=replay_counts,
        unique_positives=len(positive),
        unique_training_groups=len(groups),
        held_groups=len(held_groups),
        positive_targets=int(data[1, :, [0, 1, 4, 5, 6, 7]].sum()),
        scored_positions=int(data[1].sum()),
        nonpadding_positions=int(np.count_nonzero(data[0, :, :, 1:])),
    )
