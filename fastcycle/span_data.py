"""Align literal training answers with the same passage coordinates used at inference."""

import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from benchmark_eval.tasks import normalized
from screening.prepare import DATA, fingerprint, need

SOURCES = ('squad', 'quoref', 'drop', 'tydiqa', 'ropes', 'sciq')
WIDTHS = (128, 256, 512, 1024)
POSITIONS = 2048
MAX_LENGTH = 32
OCCURRENCES = 8


@dataclass
class Passage:
    text: str
    ids: list
    offsets: list

    @property
    def first(self):
        return len(self.ids) - len(self.offsets)

    def answer(self, start, end):
        need(self.first <= start <= end < len(self.ids), 'Span outside passage')
        return self.text[self.offsets[start - self.first][0] : self.offsets[end - self.first][1]].strip()

    def labels(self, answer):
        # Tokenizer byte fallback may give several tokens the same character offset.
        starts = {}
        ends = {}
        for i, (a, b) in enumerate(self.offsets, self.first):
            token = self.text[a:b]
            if token.strip():
                starts.setdefault(b - len(token.lstrip()), i)
                ends[a + len(token.rstrip())] = i
        found = []
        for match in re.finditer(re.escape(answer), self.text):
            start = starts.get(match.start())
            end = ends.get(match.end())
            if start is not None and end is not None and 0 <= end - start < MAX_LENGTH:
                need(self.answer(start, end) == answer, 'Alignment failed')
                found.append((start, end))
                if len(found) == OCCURRENCES:
                    break
        return found


def parse(prompt):
    body, sep, q = prompt.rpartition('Question: ')
    if not sep or not q.strip() or re.search(r'\n\s*[AB][.)]\s', q):
        return None
    _, _, text = body.partition('\n\n')
    if not text.startswith(('Passage: ', 'Background: ')):
        return None
    text = text.partition(': ')[2].strip()
    if not text:
        return None
    return q.strip(), text


def passage(tok, prompt):
    parts = parse(prompt)
    if not parts:
        return None
    q, text = parts
    prefix = tok.encode('<bos><question>\n' + q + '\n<answer>\n').ids
    body = tok.encode(text)
    ids = prefix + body.ids
    if not body.ids or len(ids) > 1024 or 0 in ids:
        return None
    return Passage(text, ids, body.offsets)


def rows():
    held_groups, held_pairs, bodies = set(), set(), set()
    pool = defaultdict(list)
    for name in ('confirmation.jsonl', 'records.jsonl'):
        with (DATA / name).open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['split'] != 'train':
                    held_groups.add(row['group'])
                    held_pairs.add(fingerprint(row['prompt'], row['answer']))
                    parts = parse(row['prompt'])
                    if parts:
                        bodies.add(normalized(parts[1]))
                elif row['source'] in SOURCES:
                    need(name == 'records.jsonl' and row['original_split'] == 'train', 'Invalid provenance')
                    pool[row['source']].append(row)
    for source in SOURCES:
        for row in pool.pop(source):
            a = row['answer']
            p = row['prompt']
            parts = parse(p)
            if not parts or not a.strip() or a != a.strip() or '\n' in a or a not in parts[1]:
                continue
            need(row['group'] not in held_groups and fingerprint(p, a) not in held_pairs, 'Holdout overlap')
            if normalized(parts[1]) not in bodies:
                yield source, p, a, row['group']


def build(run, tok, recipe):
    pools = defaultdict(list)
    rng = random.Random(recipe['seed'])
    counts = Counter()
    for source, p, a, group in rows():
        item = passage(tok, p)
        if not item or not (labels := item.labels(a)):
            continue
        width = next(w for w in WIDTHS if len(item.ids) <= w)
        pools[source, width].append((item.ids, item.first, labels, group))
        counts[source] += 1
    need(set(counts) == set(SOURCES), 'Missing reader source')
    # Draw a source uniformly, then draw a length bucket according to its records.
    # Batches within a bucket mix sources using their conditional probabilities.
    weights = {k: len(pool) / counts[k[0]] for k, pool in pools.items()}
    for pool in pools.values():
        rng.shuffle(pool)
    indices = Counter()
    steps = recipe['updates']
    ids = np.zeros((steps, POSITIONS), dtype=np.uint16)
    labels = np.full((steps, POSITIONS // min(WIDTHS), 1 + 2 * OCCURRENCES), -1, dtype=np.int32)
    widths = np.empty(steps, dtype=np.int32)
    groups = set()
    draws = Counter()
    for i, (_, w) in enumerate(rng.choices(list(weights), weights=list(weights.values()), k=steps)):
        widths[i] = w
        keys = [key for key in weights if key[1] == w]
        for j, key in enumerate(rng.choices(keys, weights=[weights[k] for k in keys], k=POSITIONS // w)):
            pool = pools[key]
            index = indices[key] % len(pool)
            if not index:
                rng.shuffle(pool)
            seq, first, spans, group = pool[index]
            indices[key] += 1
            draws[key[0]] += 1
            groups.add(group)
            ids[i, j * w : j * w + len(seq)] = seq
            labels[i, j, 0] = first
            labels[i, j, 1 : 1 + 2 * len(spans)] = np.ravel(spans)
    np.savez(run / 'batches.npz', ids=ids, labels=labels, widths=widths)
    return dict(
        eligible=counts,
        draws=draws,
        groups=len(groups),
        steps_by_width=Counter(map(str, widths)),
        positions=int(np.count_nonzero(ids)),
        examples=sum(draws.values()),
        repeated_spans=int(np.count_nonzero(labels[:, :, 3] >= 0)),
    )
