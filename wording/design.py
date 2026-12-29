"""Vary only the instruction in the frozen short-target batches."""

from collections import Counter, defaultdict

import numpy as np
from tokenizers import Tokenizer

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import load_tasks
from prompt_study.policy import phrases
from screening.launch import verify
from screening.policy import question, score
from screening.prepare import DATA, DEV, DEV_SHA256, MATH, MODEL, RECIPE, fingerprint, need
from tools.screen_report import audit, read

PRIOR = ROOT / 'runs/screen-2026-12-29'
PUBLISHED = ROOT / 'reports/screen-2026-12-29/aggregate.json'
PRIOR_HASH = '7cb44d372ba899c987f171417b5ebee191d0d4d78bfd2252d625339e45f8fc1e'
NOUN = dict(
    aqua_rat='exact option text', gsm8k='final number', math='final expression', tabmwp='short answer'
)
TRAIN = ('Give only the {}.', 'Show just the {}.', 'Write down only the {}.', 'Please return the {} only.')
HELD = dict(
    brief='Please respond with just the {}.', restricted='Your reply should contain the {} and nothing else.'
)
PHASES = ['E-train', 'A-evaluate', 'B-evaluate', 'E-evaluate']
DESIGN = dict(
    RECIPE,
    arms='ABE',
    train='E',
    controls='AB',
    wall_seconds=1800,
    prompts=['original', 'revised', *HELD],
    training_templates=list(TRAIN),
    held_out=HELD,
    prior=PRIOR_HASH,
)


def replace(prompt, source, template):
    suffix = '\n\n' + TRAIN[0].format(NOUN[source])
    need(prompt.endswith(suffix), 'Unexpected instruction')
    return prompt[: -len(suffix)] + '\n\n' + template.format(NOUN[source])


def render(task, style):
    if style in HELD:
        return replace(question(task, 'revised'), task['source'], HELD[style])
    return question(task, style)


def grade(task, style, row, scorer):
    if style not in HELD:
        return score(task, style, row, scorer)
    stats = score(task, 'original', row, scorer)
    added = phrases(render(task, style), 3).keys() - phrases(task['prompt'], 3).keys()
    stats['overlap'] = int(bool(added.intersection(phrases(row['text'], 3))))
    return stats


def tasks_for(tasks, style):
    return tasks if style == 'original' else [t for t in tasks if t['source'] in MATH]


def variants(arm):
    return DESIGN['prompts'] if arm == 'E' else list(HELD)


def spans(ids, mask):
    starts = np.flatnonzero(ids == 1)
    ends = np.flatnonzero(ids == 2) + 2
    need(len(starts) and starts[0] == 0 and ends[-1] == mask.sum(), 'Invalid packing')
    need(np.array_equal(ends[:-1], starts[1:]), 'Boundary drift')
    return list(zip(starts, ends, strict=True))


def alter(tok, ids, source, template):
    boundary = ids.index(tok.token_to_id('<answer>'))
    prompt = tok.decode(ids[2:boundary]).strip()
    updated = replace(prompt, source, template)
    prefix = tok.encode('<bos><question>\n' + updated + '\n').ids
    need(tok.encode('<bos><question>\n' + prompt + '\n').ids == ids[:boundary], 'Prompt round trip')
    need(len(prefix) == boundary, 'Answer position changed')
    start = len(tok.encode('<bos><question>\n' + prompt.rsplit('\n\n', 1)[0] + '\n\n').ids)
    need(prefix[:start] == ids[:start], 'Problem tokens changed')
    return prefix + ids[boundary:], fingerprint(updated, tok.decode(ids[boundary + 1 : -2]).strip())


def batches(tok):
    original = np.load(PRIOR / 'A.npy', allow_pickle=False)
    fixed = np.load(PRIOR / 'B.npy', allow_pickle=False)
    varied = fixed.copy()
    draws = read(PRIOR / 'draws.json')
    counts = defaultdict(Counter)
    pairs = set()
    for pos, (source, indices) in enumerate(draws):
        if source not in MATH:
            need(np.array_equal(original[:, pos], fixed[:, pos]), 'Unexpected non-math change')
            continue
        a, b = spans(*original[:, pos]), spans(*fixed[:, pos])
        for (i, j), (k, end), _ in zip(a, b, indices, strict=True):
            ids = fixed[0, pos, k:end].tolist()
            if ids == original[0, pos, i:j].tolist():
                continue
            index = counts[source].total() % len(TRAIN)
            new, key = alter(tok, ids, source, TRAIN[index])
            need(key not in pairs, 'Duplicate transformed pair')
            pairs.add(key)
            varied[0, pos, k:end] = new
            counts[source][str(index)] += 1
    coverage = read(PRIOR / 'coverage.json')['training']['B']
    need(all(counts[s].total() == coverage[s]['changed'] for s in MATH), 'Selection drift')
    need(len(pairs) == 358 and np.array_equal(varied[1], fixed[1]), 'Mask or target drift')
    return (
        varied,
        pairs,
        dict(
            training={'E': coverage}, by_template=counts, changed_token_positions=int(np.sum(fixed != varied))
        ),
    )


def isolation(pairs):
    import json

    held = tuple(t.format(n) for t in HELD.values() for n in NOUN.values())
    for name in ('records.jsonl', 'confirmation.jsonl'):
        with (DATA / name).open() as stream:
            for line in stream:
                row = json.loads(line)
                need(fingerprint(row['prompt'], row['answer']) not in pairs, 'Existing pair')
                if row['split'] == 'train':
                    need(not any(s in row['prompt'] for s in held), 'Held instruction in training')


def build(run):
    need(sha(DEV) == DEV_SHA256, 'Development suite changed')
    prior = audit(PRIOR, PRIOR_HASH)
    published = read(PUBLISHED)
    need(
        prior['arms'] == published['arms'] and published['plan_sha256'] == PRIOR_HASH, 'Prior audit mismatch'
    )
    tok = Tokenizer.from_file(str(MODEL / 'tokenizer.json'))
    varied, pairs, coverage = batches(tok)
    tasks = load_tasks(DEV)
    lengths = {}
    for style in DESIGN['prompts']:
        group = tasks_for(tasks, style)
        need(len(group) == (1269 if style == 'original' else 128), 'Suite incomplete')
        lengths[style] = max(
            len(tok.encode('<bos><question>\n' + render(t, style) + '\n<answer>\n').ids) for t in group
        )
    need(max(lengths.values()) <= 768, 'Context exceeded')
    isolation(pairs)
    verify(PRIOR, PRIOR_HASH, full=True)
    run.mkdir(mode=0o700, parents=True, exist_ok=False)
    np.save(run / 'E.npy', varied, allow_pickle=False)
    write(run / 'coverage.json', dict(**coverage, max_prompt=lengths))
