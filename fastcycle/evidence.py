"""Fit lexical and date evidence using only the two verified Fresh47 train splits."""

import math
import re
from collections import Counter, defaultdict

import numpy as np

from screening.prepare import DATA, need

SOURCES = ('triviaqa', 'tydiqa')
YEAR = re.compile(r'\b[12]\d{3}\b')


def files(source):
    return [DATA / f'{source}.train{suffix}' for suffix in ('.bin', '.index.npy')]


def records(tok, source):
    data, index = files(source)
    raw = np.memmap(data, mode='r', dtype=np.uint16)
    for offset, n in np.load(index, allow_pickle=False):
        text = tok.decode(raw[offset : offset + n].tolist(), skip_special_tokens=False)
        q, sep, a = text.partition('\n<answer>\n')
        need(sep and a.endswith('<eos>\n'), 'Unexpected training record')
        yield q.rsplit('Question: ', 1)[-1].strip(), a[:-6].strip()


def words(text):
    return re.findall(r'\w+', text.casefold())


class Evidence:
    def __init__(self, questions, spans):
        counts = Counter()
        dates = Counter()
        for q, a in spans:
            tokens = words(q)
            if tokens:
                counts[tokens[0]] += 1
                if YEAR.search(a):
                    dates[tokens[0]] += 1
        self.temporal = {w for w, n in counts.items() if n >= 30 and dates[w] / n >= 0.7}
        self.answers = []
        self.index = defaultdict(list)
        for q, a in questions:
            for term in sorted(set(words(q))):
                self.index[term].append(len(self.answers))
            self.answers.append(a)
        self.idf = {
            term: math.log((1 + len(self.answers)) / (1 + len(ids))) ** 2 for term, ids in self.index.items()
        }
        self.norm = [0.0] * len(self.answers)
        for term, ids in self.index.items():
            for i in ids:
                self.norm[i] += self.idf[term]

    def answer(self, prompt):
        context, sep, q = prompt.rpartition('Question: ')
        if not sep or not words(q):
            return None
        if 'Passage: ' in context and words(q)[0] in self.temporal:
            years = YEAR.findall(context.split('Passage: ', 1)[1])
            if len(set(years)) == 1:
                return 'year', years[0]
        if not context.startswith('Answer this factual question'):
            return None
        scores = Counter()
        norm = 0.0
        terms = set(words(q))
        for term in sorted(terms):
            weight = self.idf.get(term, math.log(1 + len(self.answers)) ** 2)
            norm += weight
            for i in self.index.get(term, ()):
                scores[i] += weight
        if not scores or norm == 0:
            return None
        best = max(scores, key=lambda i: scores[i] / math.sqrt(self.norm[i]) if self.norm[i] else 0)
        if self.norm[best] and scores[best] / math.sqrt(norm * self.norm[best]) >= 0.50:
            return 'retrieval', self.answers[best]
        return None
