"""Count and filter original training facts independently of every model prediction."""

import json
import re
from collections import defaultdict

from benchmark_eval.storage import sha
from benchmark_eval.tasks import normalized
from screening.prepare import DATA, encode, need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import acquisition_data as old
from .long_panel import grams
from .replication_panel import body_key
from .study_acquisition import FACTS, RECIPE
from .study_joint import parent


def words(s):
    return ' '.join(re.findall(r'\w+', s.casefold()))


def inventory():
    tok = load_tokenizer(parent())
    groups, prompts, bodies = old.exclusions()
    previous, answers = old.previous(tok)
    prompts.update(previous)
    blocked = old.first.exclusions()
    need(sha(FACTS) == RECIPE['facts'], 'Prior cohort drift')
    for r in read(FACTS):
        groups.add(r['group'])
        answers.add(normalized(r['answer']))
        prompts.update(map(normalized, old.probes(r) + old.frames(r, True)))
    previous_answers = {words(a) for a in answers}
    path = DATA / 'records.jsonl'
    for g, p in old.development_rows(path):
        groups.add(g)
        prompts.add(normalized(p))
    with (DATA / 'confirmation.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            groups.add(r['group'])
            prompts.add(normalized(r['prompt']))
    pool = defaultdict(list)
    refs = defaultdict(set)
    with path.open() as stream:
        for line in stream:
            if '"triviaqa"' not in line:
                continue
            r = json.loads(line)
            if r['source'] != 'triviaqa' or r['split'] != 'train':
                continue
            need(r['original_split'] == 'train', 'Wrong split')
            p, a = r['prompt'], r['answer']
            if normalized(p) in prompts:
                groups.add(r['group'])
            change = old.transform(p.removeprefix(old.first.FACT_HEADER))
            if not change:
                continue
            kind, qs = change
            refs[words(p)].add(words(a))
            if (
                not old.first.fact(tok, p, a)
                or not words(a)
                or words(a) in previous_answers
                or any(' ' + words(a) + ' ' in ' ' + words(q) + ' ' for q in qs)
            ):
                continue
            item = dict(kind=kind, questions=qs, answer=a, group=r['group'])
            if any(
                normalized(q) in prompts
                or body_key(q) in bodies
                or not blocked.isdisjoint(grams(q))
                or len(encode(tok, q, a)) > 64
                or old.method(tok, q) != 'causal'
                for q in set(old.frames(item, True) + old.probes(item))
            ):
                continue
            pool[kind].append(item)
    return {
        k: [
            r
            for r in rows
            if r['group'] not in groups and len(refs[words(old.first.FACT_HEADER + r['questions'][0])]) == 1
        ]
        for k, rows in pool.items()
    }


def counts(pool):
    return {
        k: dict(
            records=len(rows),
            groups=len({r['group'] for r in rows}),
            subjects=len({words(r['questions'][0]) for r in rows}),
            answers=len({words(r['answer']) for r in rows}),
        )
        for k, rows in pool.items()
    }


if __name__ == '__main__':
    print(json.dumps(counts(inventory()), sort_keys=True, indent=2))
