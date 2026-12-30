"""Private out-of-source question sample. No external labels are needed for overlap screening."""

import json
import random
import re
from collections import Counter, defaultdict

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import normalized
from screening.prepare import DATA, need

from .adapter_panel import SPLITS
from .options import encode_options, parse_options

SOURCE = ROOT / 'runs/long197-input-2026-12-30/test.parquet'
DIGEST = '74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7'
SUBJECTS = (
    'astronomy',
    'conceptual_physics',
    'elementary_mathematics',
    'college_mathematics',
    'high_school_geography',
    'high_school_psychology',
    'prehistory',
    'high_school_statistics',
    'high_school_government_and_politics',
    'high_school_microeconomics',
    'philosophy',
    'high_school_macroeconomics',
)
QUOTA = 64
WORD = re.compile(r'\w+')


def grams(text):
    words = WORD.findall(text.casefold())
    for i in range(len(words) - 11):
        yield tuple(words[i : i + 12])


def question(row):
    stem = row['question'].strip()
    options = [' '.join(x.split()) for x in row['choices']]
    if len(options) != 4 or not all(options) or len(set(map(normalized, options))) != 4 or not stem:
        return None
    return (
        'Choose the correct answer.\n\nQuestion: '
        + stem
        + '\n'
        + '\n'.join(f'{label}. {text}' for label, text in zip('ABCD', options, strict=True))
    )


def pool(tok):
    import pyarrow.parquet as pq

    need(sha(SOURCE) == DIGEST, 'Changed external file')
    table = pq.read_table(SOURCE, columns=['subject', 'question', 'choices'])
    result = defaultdict(list)
    index = defaultdict(set)
    for i, row in enumerate(table.to_pylist()):
        if row['subject'] not in SUBJECTS:
            continue
        prompt = question(row)
        if not prompt:
            continue
        parsed = parse_options(prompt)
        if not parsed or len(parsed.answers) != 4 or not encode_options(tok, parsed):
            continue
        runs = set(grams(row['question']))
        if not runs:
            continue
        for g in runs:
            index[g].add(i)
        result[row['subject']].append((i, prompt, normalized(row['question']), runs))
    return result, index


def draw(tok, seed):
    pool_by_subject, index = pool(tok)
    blocked = set()
    counts = Counter()
    for name in ('confirmation.jsonl', 'records.jsonl'):
        with (DATA / name).open() as stream:
            for line in stream:
                row = json.loads(line)
                counts[row['split']] += 1
                for gram in grams(row['prompt']):
                    if gram in index:
                        blocked.update(index[gram])
    need(counts == SPLITS, 'Incomplete exclusion scan')
    rng = random.Random(seed)
    used = set()
    stems = set()
    selected = []
    for subject in SUBJECTS:
        rows = pool_by_subject[subject]
        rng.shuffle(rows)
        count = 0
        for i, p, stem, runs in rows:
            if i in blocked or stem in stems or used.intersection(runs):
                continue
            used.update(runs)
            stems.add(stem)
            selected.append((i, subject, p))
            count += 1
            if count == QUOTA:
                break
        need(count == QUOTA, 'Too few distinct questions for ' + subject)
    rng.shuffle(selected)
    return selected, dict(
        items=len(selected),
        subjects=list(SUBJECTS),
        per_subject=QUOTA,
        overlap_exclusions=len(blocked),
        eligible_before_overlap={k: len(v) for k, v in pool_by_subject.items()},
        scanned=counts,
        source_sha256=DIGEST,
    )


def seal(folder):
    import secrets

    from benchmark_eval.storage import write
    from screening.prepare import original_inputs, verify_inputs
    from slm.artifacts import load_tokenizer

    from .study_joint import parent

    verify_inputs(original_inputs())
    seed = secrets.token_hex(32)
    folder.mkdir(mode=0o700)
    selected, coverage = draw(load_tokenizer(parent()), seed)
    write(folder / 'selection.json', dict(seed=seed, indices=[i for i, _, _ in selected]))
    write(folder / 'requests.json', [p for _, _, p in selected])
    write(
        folder / 'seal.json',
        dict(
            coverage=coverage,
            sampler=sha(__file__),
            key=sha(folder / 'selection.json'),
            requests=sha(folder / 'requests.json'),
        ),
    )
    return sha(folder / 'seal.json')
