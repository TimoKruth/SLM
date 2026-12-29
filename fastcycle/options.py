"""Parse answer sets only from visible prompts and score every option in a shared context."""

import re
from dataclasses import dataclass

from benchmark_eval.tasks import normalized
from screening.prepare import need

from .adapter import displayed

LIMIT = 8


@dataclass(frozen=True)
class Options:
    stem: str
    texts: tuple
    answers: tuple
    kind: str

    def target(self, value):
        if self.kind == 'display':
            value = value.removesuffix('\n"').rsplit('Answer:', 1)[-1].strip()
        match = [i for i, a in enumerate(self.answers) if normalized(value) == normalized(a)]
        if len(match) == 1:
            return match[0]
        return None


def parse_options(prompt):
    header, _, body = prompt.partition('\n\n')
    shown = displayed(prompt)
    if shown:
        tail = prompt.rstrip().removesuffix('\n"')
        stem = tail.rsplit('\n', len(shown))[0].strip()
        texts = tuple(t for _, t, _ in shown)
        answers = tuple(full if full[1] == ')' else t for _, t, full in shown)
        kind = 'display'
    elif header == 'Fill in the blank with the correct option.':
        stem, sep, suffix = prompt.rpartition('\nOptions: ')
        texts = answers = tuple(s.strip() for s in suffix.split(';'))
        if not sep or len(texts) != 2:
            return None
        kind = 'blank'
    elif header == 'Choose the correct option, A or B.':
        match = re.fullmatch(r'(.+?)\s+\(A\)\s*(.+?)\s+\(B\)\s*(.+)', prompt, re.S)
        if not match:
            return None
        stem = match[1]
        texts = (match[2].strip(), match[3].strip())
        answers = ('A', 'B')
        kind = 'inline'
    elif body and header in (
        'Classify the hypothesis as entailment, neutral, or contradiction.',
        'Classify the hypothesis as entailment, or neutral.',
    ):
        stem = prompt
        texts = answers = (
            ('entailment', 'neutral', 'contradiction')
            if 'contradiction' in header
            else ('entailment', 'neutral')
        )
        kind = 'entailment'
    elif body and ('answer yes or no' in header.lower()):
        stem = prompt
        texts = answers = ('yes', 'no')
        kind = 'boolean'
    else:
        return None
    if not stem or len(set(map(normalized, texts))) != len(texts) or not all(texts):
        return None
    return Options(stem, texts, answers, kind)


@dataclass
class Encoded:
    prefix: list
    options: list

    def __len__(self):
        return len(self.prefix) + sum(map(len, self.options))

    def ordered(self, order):
        need(sorted(order) == list(range(len(self.options))), 'Invalid option permutation')
        ids = self.prefix.copy()
        ends = [-1] * LIMIT
        for index in order:
            ids.extend(self.options[index])
            # Store each option's end in its original slot, even under a permutation.
            ends[index] = len(ids) - 1
        return ids, ends


def encode_options(tok, parsed):
    if parsed is None:
        return None
    prefix = tok.encode('<bos><question>\n' + parsed.stem + '\n<answer>\n').ids
    options = [tok.encode(text + '<eos>').ids for text in parsed.texts]
    result = Encoded(prefix, options)
    if len(result) > 1024 or 0 in prefix or any(0 in v or len(v) < 2 for v in options):
        return None
    return result
