"""Original-train factual pairs and schedule permutations for a crossover study."""

import json
import random
import re
from collections import Counter, defaultdict

import numpy as np

from benchmark_eval.tasks import normalized
from screening.prepare import DATA, encode, need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import learning_data as first
from .align_data import loss_mask
from .joint_inference import method
from .learning_batches import table, unpack
from .long_panel import grams
from .recall_data import HEADERS
from .retired_panels import development_rows, exclusions
from .study_joint import parent

SEEDS = [30126001, 30126002]
TEST = 'Return only a short factual answer.\n\nQuestion: '
RULES = {
    'author': ('Who wrote ', 'Name the author of ', 'Who is credited with writing '),
    'director': ('Who directed ', 'Name the director of ', 'Who is credited with directing '),
    'country': ('In which country ', 'In what country ', 'In which nation '),
    'composer': ('Who composed ', 'Name the composer of ', 'Who is credited with composing '),
    'year': ('In which year ', 'In what year ', 'During which year '),
}
SIZE = 96
WIDTH = 64
STEPS = SIZE * 32 // 8
WINDOW = STEPS // 4
PROBES = ('original', 'instruction', 'wording', 'joint')


def transform(question):
    if not question.endswith('?') or question.count('?') != 1 or '\n' in question:
        return None
    for name, (opening, train, test) in RULES.items():
        if question.casefold().startswith(opening.casefold()):
            body = question[len(opening) : -1].strip()
            if len(re.findall(r'\w+', body)) < 3 or body.casefold().startswith(('and ', 'or ')):
                return None
            return name, [
                question,
                train + body + ('.' if train.startswith('Name') else '?'),
                test + body + '?',
            ]
    return None


def previous(tok):
    prompts = set()
    answers = set()
    t = table('clean', first.SEEDS[0])
    for i, task in enumerate(first.schedule(first.SEEDS[0])):
        if task != 'fact':
            continue
        for row in unpack(t, task, i)[0]:
            ids = row[row > 0].tolist()
            text = tok.decode(ids, skip_special_tokens=False)
            p, _, raw = text.removeprefix('<bos><question>\n').partition('\n<answer>\n')
            a = raw.removesuffix('<eos>\n')
            need(encode(tok, p, a) == ids, 'Previous example drift')
            prompts.add(normalized(p))
            answers.add(normalized(a))
    need(len(prompts) == len(answers) == 1920, 'Prior inventory drift')
    prompts.update(map(normalized, read(first.ROOT_DATA / 'recall.json')))
    answers.update(map(normalized, read(first.ROOT_DATA / 'answers.json')))
    return prompts, answers


def probes(row):
    q, _, changed = row['questions']
    return [first.FACT_HEADER + q, TEST + q, first.FACT_HEADER + changed, TEST + changed]


def frames(row, augment):
    return [h + row['questions'][int(augment and j >= 4)] for j, h in enumerate(HEADERS * 2)]


def select():
    tok = load_tokenizer(parent())
    groups, prompts, _ = exclusions()
    old, answers = previous(tok)
    prompts.update(old)
    blocked = first.exclusions()
    path = DATA / 'records.jsonl'
    for group, p in development_rows(path):
        groups.add(group)
        prompts.add(normalized(p))
    with (DATA / 'confirmation.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            groups.add(row['group'])
            prompts.add(normalized(row['prompt']))
    pool = defaultdict(list)
    with path.open() as f:
        for line in f:
            if '"triviaqa"' not in line:
                continue
            row = json.loads(line)
            if row['source'] != 'triviaqa' or row['split'] != 'train':
                continue
            need(row['original_split'] == 'train', 'Wrong split')
            p, a = row['prompt'], row['answer']
            if normalized(p) in old:
                groups.add(row['group'])
            change = transform(p.removeprefix(first.FACT_HEADER))
            if not change or not first.fact(tok, p, a) or normalized(a) in answers:
                continue
            kind, qs = change
            pool[kind].append(dict(kind=kind, questions=qs, answer=a, group=row['group']))
    rng = random.Random(30126000)
    selected = []
    for kind in RULES:
        quota = {'country': 32, 'composer': 16}.get(kind, 48)
        rng.shuffle(pool[kind])
        chosen = []
        for row in pool[kind]:
            a = row['answer']
            if row['group'] in groups or normalized(a) in answers:
                continue
            questions = set(probes(row) + frames(row, True))
            if any(
                normalized(p) in prompts
                or not blocked.isdisjoint(grams(p))
                or len(encode(tok, p, a)) > WIDTH
                or method(tok, p) != 'causal'
                for p in questions
            ):
                continue
            if any(' ' + normalized(a) + ' ' in ' ' + normalized(q) + ' ' for q in row['questions']):
                continue
            chosen.append(row)
            answers.add(normalized(a))
            groups.add(row['group'])
            prompts.update(map(normalized, questions))
            if len(chosen) == quota:
                break
        need(len(chosen) == quota, f'Not enough {kind} facts: {len(chosen)}')
        selected.append(chosen)
    authors, directors, countries, composers, years = selected
    extra = countries + composers
    strata = [authors, directors, [extra[part * 16 + j] for j in range(16) for part in range(3)], years]
    rows = [row for i in range(48) for row in (bucket[i] for bucket in strata)]
    need(
        len({r['group'] for r in rows}) == len({normalized(r['answer']) for r in rows}) == 2 * SIZE, 'Overlap'
    )
    return rows


def pack(tok, rows, augment):
    ids = np.zeros((8, SIZE, WIDTH), dtype=np.int32)
    labels = np.zeros_like(ids)
    need(len(rows) == SIZE, 'Bad fold')
    for j, row in enumerate(rows):
        for frame, p in enumerate(frames(row, augment)):
            x = encode(tok, p, row['answer'])
            need(len(x) <= WIDTH and 0 not in x, 'Invalid encoding')
            ids[frame, j, : len(x)] = x
            labels[frame, j, : len(x)] = loss_mask(x, tok)
    return ids, labels


def schedule(seed, cluster):
    rng = random.Random(seed)
    blocks = [[] for _ in range(4)]
    for stratum in range(4):
        ids = list(range(stratum, SIZE, 4))
        rng.shuffle(ids)
        for j, index in enumerate(ids):
            blocks[j % 4].append(index)
    for window in range(4):
        batches = {}
        for frame in range(8):
            for g, block in enumerate(blocks):
                order = block.copy()
                rng.shuffle(order)
                batches[g, frame] = [tuple(order[i : i + 8]) for i in range(0, len(order), 8)]
        order = [(window + j) % 4 for j in range(4)]
        slots = (
            [(g, f) for g in order for f in range(8)]
            if cluster
            else [(g, f) for f in range(8) for g in order]
        )
        for g, f in slots:
            for batch in batches[g, f]:
                yield f, batch


def validate(spaced, clustered):
    need(len(spaced) == len(clustered) == STEPS, 'Step count drift')
    gaps = []
    for plan in (spaced, clustered):
        last = {}
        distances = []
        for i, (frame, ids) in enumerate(plan):
            need(len(set(ids)) == len(ids) == 8, 'Batch mismatch')
            for j in ids:
                if j in last:
                    distances.append(i - last[j])
                last[j] = i
        gaps.append(round(float(np.median(distances)), 2))
    for start in range(0, STEPS, WINDOW):
        left, right = [s[start : start + WINDOW] for s in (spaced, clustered)]
        need(Counter(left) == Counter(right), 'Changed intact batches')
        need(
            Counter((f, j) for f, b in left for j in b) == {(f, j): 1 for f in range(8) for j in range(SIZE)},
            'Exposure mismatch',
        )
    need(gaps[0] > gaps[1], 'Spacing did not change')
    return gaps
