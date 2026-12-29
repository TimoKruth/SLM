"""Repack the frozen screen's training draws. Never use development references as targets."""

import json
from collections import Counter, defaultdict

import numpy as np
from tokenizers import Tokenizer

from benchmark_eval.tasks import grade, legacy_scorer, prompt_for
from screening.prepare import DATA, MODEL, SEED, UPDATES, Sampler, draws, encode, fingerprint, need
from tools.inspect_math_targets import target
from tools.screen_report import read
from wording.design import PRIOR

EXTERNAL = {'apps', 'mbpp', 'code_contests', 'spider', 'wikisql', 'samsum', 'hellaswag', 'piqa'}


def transform(row, scorer):
    source = row['source']
    if source in EXTERNAL:
        return None
    t = dict(source=source, kind='legacy_proxy', prompt=row['prompt'], reference=row['answer'], legacy=row)
    answer = row['answer'].strip()
    if source in ('math', 'gsm8k'):
        answer = target(t)
    elif source in ('aqua_rat', 'qasc'):
        if answer.count('Answer:') != 1:
            return None
        answer = answer.rsplit('Answer:', 1)[1].strip()
    if not answer or '\n' in answer:
        return None
    completion = 'Final answer: ' + answer
    if not grade(t, completion, scorer)['correct']:
        return None
    return prompt_for(t), completion


def loss_mask(ids, tok):
    marker = tok.token_to_id('<answer>')
    eos = tok.token_to_id('<eos>')
    need(ids.count(marker) == 1 and ids.count(eos) == 1 and ids[-2] == eos, 'Malformed answer boundary')
    start = ids.index(marker) + 2
    need(start < len(ids) - 2, 'Empty answer')
    return [0] * start + [1] * (len(ids) - start - 1) + [0]


def build_batches(run):
    tok = Tokenizer.from_file(str(MODEL / 'tokenizer.json'))
    sampler = Sampler(DATA, 'train', SEED)
    sample = list(draws(sampler))
    need([list(t) for t in sample] == read(PRIOR / 'draws.json'), 'Original draws changed')
    selected = {(s, i) for s, indices in sample for i in indices}
    indices = Counter()
    records = {}
    held = set()
    groups = set()
    train_groups = set()
    scorer = legacy_scorer()
    for name in ('confirmation.jsonl', 'records.jsonl'):
        with (DATA / name).open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['split'] != 'train':
                    groups.add(row['group'])
                    held.add(fingerprint(row['prompt'], row['answer']))
                    continue
                need(row['original_split'] == 'train' and name == 'records.jsonl', 'Bad split')
                source = row['source']
                index = indices[source]
                indices[source] += 1
                if (source, index) in selected:
                    records[source, index] = row
                    train_groups.add(row['group'])
    need(len(records) == len(selected) and not train_groups.intersection(groups), 'Bad partition')
    array = np.zeros((2, 2 * UPDATES, 1025), dtype=np.uint16)
    counts = defaultdict(Counter)
    for pos, (source, indices) in enumerate(sample):
        batch = []
        size = 0
        stats = counts[source]
        for index in indices:
            row = records[source, index]
            raw = encode(tok, row['prompt'], row['answer'])
            off, n = sampler.indices[source][index]
            need(raw == sampler.tokens[source][off : off + n].tolist(), 'Token mismatch')
            need(fingerprint(row['prompt'], row['answer']) not in held, 'Overlap')
            size += len(raw)
            batch.append((raw, row))
        applied = 0
        for raw, row in batch:
            ids = raw
            # Choose alternating eligible records within each source before the space check.
            converted = transform(row, scorer)
            if converted is not None:
                stats['eligible'] += 1
                if stats['eligible'] % 2 == 1:
                    candidate = encode(tok, *converted)
                    if len(candidate) <= 1024 and size + len(candidate) - len(raw) <= 1025:
                        need(fingerprint(*converted) not in held, 'Transformed overlap')
                        ids = candidate
                        size += len(ids) - len(raw)
                        stats['converted'] += 1
                    else:
                        stats['fallback'] += 1
            mask = loss_mask(ids, tok)
            array[:, pos, applied : applied + len(ids)] = [ids, mask]
            applied += len(ids)
            stats.update(records=1, targets=sum(mask))
        need(applied == size and size <= 1025, 'Invalid packing')
        stats.update(sequences=1, tokens=size - 1)
    need(len(counts) == 47 and np.all(array[1].sum(axis=1) > 0), 'Missing training coverage')
    np.save(run / 'F.npy', array, allow_pickle=False)
    return dict(sources=counts, total=sum(counts.values(), Counter()))
