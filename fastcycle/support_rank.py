"""Sparse training-window evidence and regularized conditional choice models."""

import json
import math
import re
from array import array
from collections import defaultdict
from heapq import nsmallest

import numpy as np

from benchmark_eval.tasks import normalized
from screening.prepare import DATA, need

from . import learning_data, retired_panels
from .long_panel import grams
from .options import LIMIT, parse_options
from .replication_panel import body_key

SOURCES = {'triviaqa', 'squad', 'tydiqa', 'hotpotqa', 'quoref', 'drop', 'ropes', 'sciq'}
WORD = re.compile(r'[^\W_]+')
N = 10
ARMS = ('control', 'prior', 'independent', 'supported')


def words(text):
    return [w for w in WORD.findall(text.casefold()) if 2 <= len(w) <= 40]


def documents(guard, notify, counts, extra):
    groups, prompts, bodies = retired_panels.exclusions()
    groups.update(extra)
    blocked = learning_data.exclusions()
    with (DATA / 'records.jsonl').open() as f:
        for i, line in enumerate(f):
            if i % 2048 == 0:
                guard()
                notify(i)
            row = json.loads(line)
            if row['source'] not in SOURCES or row['split'] != 'train' or row['original_split'] != 'train':
                continue
            p = row['prompt']
            if (
                row['group'] in groups
                or normalized(p) in prompts
                or body_key(p) in bodies
                or not blocked.isdisjoint(grams(p))
            ):
                continue
            counts[row['source']] += 1
            yield p + ' ' + row['answer']


class Index:
    def __init__(self, documents, guard=lambda: None):
        docs = {}
        postings = defaultdict(lambda: array('I'))
        for i, text in enumerate(documents):
            if i % 2048 == 0:
                guard()
            tokens = words(text)
            for start in range(0, len(tokens), 60):
                chunk = tokens[start : start + 80]
                s = ' ' + ' '.join(chunk) + ' '
                if chunk and s not in docs:
                    docs[s] = len(docs)
                    for w in set(chunk):
                        postings[w].append(docs[s])
                if start + 80 >= len(tokens):
                    break
        self.docs = list(docs)
        n = len(docs)
        self.postings = {w: ids for w, ids in postings.items() if 2 <= len(ids) <= n * 0.02}
        self.idf = {w: math.log((n + 1) / (1 + len(ids))) for w, ids in self.postings.items()}

    def retrieve(self, stem):
        # Only the question supplies retrieval terms. Option words never affect window selection.
        terms = sorted((w for w in stem if w in self.idf), key=lambda w: (-self.idf[w], w))[:10]
        mass = sum(self.idf[t] for t in terms)
        scores = defaultdict(float)
        for t in terms:
            for j in self.postings[t]:
                scores[j] += self.idf[t]
        best = nsmallest(32, scores, key=lambda j: (-scores[j], j))
        return [(scores[j] / mass, self.docs[j]) for j in best]

    def features(self, item):
        stem = set(words(item.stem.partition('Question: ')[-1]))
        docs = self.retrieve(stem)
        x = np.zeros((LIMIT, N))
        for j, text in enumerate(item.texts):
            tokens = words(text)
            novel = set(tokens) - stem
            known = sorted(t for t in novel if t in self.idf)
            norm = sum(self.idf[t] for t in known)
            x[j, :4] = [
                math.log1p(len(tokens)),
                math.log1p(len(novel)),
                len(known) / max(len(novel), 1),
                norm / max(len(known), 1),
            ]
            if not known or not docs:
                continue
            phrases = [
                ' ' + a + ' ' + b + ' ' for a, b in zip(tokens, tokens[1:]) if a in known or b in known
            ]
            rows = []
            for weight, doc in docs:
                found = [t for t in known if ' ' + t + ' ' in doc]
                frac = len(found) / len(known)
                weighted = sum(self.idf[t] for t in found) / norm
                phrase = float(any(p in doc for p in phrases))
                rows.append(
                    [
                        frac,
                        weight * frac,
                        weight * weighted,
                        weight * phrase,
                        weight * weighted,
                        float(bool(found)),
                    ]
                )
            values = np.array(rows)
            x[j, 4:8] = values[:, :4].max(axis=0)
            x[j, 8:] = values[:, 4:].mean(axis=0)
        return x


def matrix(index, questions, guard, notify):
    x = np.empty((len(questions), LIMIT, N))
    for j, p in enumerate(questions):
        guard()
        x[j] = index.features(parse_options(p))
        if j % 64 == 0 or j + 1 == len(questions):
            notify(j + 1, len(questions))
    return x


def center(x, base):
    valid = np.isfinite(base)
    need(
        x.shape == (*base.shape, N) and np.isfinite(x).all() and np.all(valid.sum(axis=1) >= 4), 'Bad design'
    )
    mean = (x * valid[:, :, None]).sum(axis=1) / valid.sum(axis=1)[:, None]
    return np.where(valid[:, :, None], x - mean[:, None, :], 0)


def objective(x, base, y, w):
    s = base + x @ w
    s -= s.max(axis=1, keepdims=True)
    prob = np.exp(s)
    denom = prob.sum(axis=1)
    prob /= denom[:, None]
    loss = np.mean(np.log(denom) - s[np.arange(len(y)), y]) + 0.01 * (w @ w)
    mean = (prob[:, :, None] * x).sum(axis=1)
    grad = (mean - x[np.arange(len(y)), y]).mean(axis=0) + 0.02 * w
    flat = x.reshape(-1, len(w))
    hess = ((flat.T * prob.ravel()) @ flat - mean.T @ mean) / len(y) + 0.02 * np.eye(len(w))
    return loss, grad, hess


def design(x, base, name):
    if name == 'independent':
        base = np.where(np.isfinite(base), 0.0, -np.inf)
    return x[:, :, :4] if name == 'prior' else x, base


def fit(x, base, y, guard, step):
    x = center(x, base)
    scales = np.maximum(np.sqrt((x * x).sum(axis=(0, 1)) / np.isfinite(base).sum()), 1e-8)
    result = {'scale': scales}
    stats = {}
    for name in ARMS[1:]:
        data, offset = design(x / scales, base, name)
        w = np.zeros(data.shape[-1])
        for i in range(40):
            guard()
            loss, g, h = objective(data, offset, y, w)
            if np.linalg.norm(g) < 1e-7:
                break
            with step():
                direction = np.linalg.solve(h, g)
                for k in range(25):
                    candidate = w - direction * (0.5**k)
                    if objective(data, offset, y, candidate)[0] <= loss - 1e-4 * (0.5**k) * (g @ direction):
                        w = candidate
                        break
                else:
                    raise ValueError('Line search failed')
        else:
            raise ValueError('Unconverged fit')
        need(np.isfinite(w).all() and np.isfinite(loss), 'Invalid weights')
        result[name] = w
        stats[name] = dict(steps=i, loss=float(loss), gradient=float(np.linalg.norm(g)))
    return result, stats


def predict(x, base, fit):
    out = {'control': base.argmax(axis=1).tolist()}
    x = center(x, base) / fit['scale']
    for name in ARMS[1:]:
        data, offset = design(x, base, name)
        correction = data @ fit[name]
        if name != 'independent':
            correction = np.clip(correction, -1, 1)
        out[name] = (offset + correction).argmax(axis=1).tolist()
    return out
