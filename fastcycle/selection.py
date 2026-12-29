"""Rank only displayed options. All other answers come from the frozen F journals."""

import json
import math
from collections import Counter, defaultdict
from statistics import median

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import grade, legacy_scorer, load_tasks, prompt_for
from prompt_study.policy import CHOICE_SOURCES, options
from screening.policy import layout, score
from screening.prepare import DEV, need
from slm.artifacts import load_tokenizer, resolve_model, validate_weights
from slm.breadth import EVALUATION_SOURCE_FAMILY
from tools.screen_report import pairs, read

from .alignment import PILOT

FOLDER = ROOT / 'runs/alignment-2026-12-29/F'
REFERENCE = ROOT / 'reports/alignment-2026-12-29/aggregate.json'
SUITES = {'pilot': PILOT, 'original': DEV}
RECIPE = dict(seconds=600, phases=['rank'], metric='mean_log_probability_with_eos')


def worker(phase):
    return 'fastcycle.select_worker'


def model_files():
    return resolve_model(FOLDER, 'checkpoint-0001000')


def inputs(run):
    return [
        ROOT / 'fastcycle/launch.py',
        ROOT / 'fastcycle/decoding.py',
        ROOT / 'fastcycle/select_worker.py',
        ROOT / 'fastcycle/alignment.py',
        ROOT / 'fastcycle/align_data.py',
        ROOT / 'wording/design.py',
        ROOT / 'reports/selection-2026-12-29/PROTOCOL.md',
        REFERENCE,
        *SUITES.values(),
        *model_files().inputs,
        *(FOLDER / (name + '.jsonl') for name in SUITES),
    ]


def candidates(task):
    if task['source'] not in CHOICE_SOURCES:
        return []
    # Pass only visible fields to the parser, including for the two exceptional layouts.
    view = layout(
        dict(
            source=task['source'],
            prompt=task['prompt'],
            legacy={'choices': task['legacy'].get('choices')},
            reference='',
        )
    )
    count = len(options(view))
    lines = view['prompt'].strip().splitlines()[-count:]
    return [line.strip() if task['source'] == 'aqua_rat' else line[2:].strip() for line in lines]


def encode(tok, task, pilot):
    prompt = prompt_for(task) if pilot else task['prompt']
    prefix = '<bos><question>\n' + prompt + '\n<answer>\n' + ('Final answer:' if pilot else '')
    ids = tok.encode(prefix).ids
    examples = []
    for option in candidates(task):
        full = tok.encode(prefix + (' ' if pilot else '') + option + '<eos>').ids
        need(full[: len(ids)] == ids and len(ids) < len(full) <= 1024, 'Invalid answer boundary or length')
        examples.append((ids, full[len(ids) :]))
    return examples


def prepare(run):
    ref = read(REFERENCE)
    files = model_files()
    need(
        sha(files.weights) == ref['training']['weights'] and validate_weights(files) == 97536768,
        'Model mismatch',
    )
    tok = load_tokenizer(files)
    counts = {}
    for name, path in SUITES.items():
        key = 'journal' if name == 'pilot' else 'journal_sha256'
        need(sha(FOLDER / (name + '.jsonl')) == ref[name][key], 'Journal drift')
        sizes = [
            len(encode(tok, t, name == 'pilot')) for t in load_tasks(path) if t['source'] in CHOICE_SOURCES
        ]
        need(len(sizes) == (17 if name == 'pilot' else 393), 'Choice coverage')
        counts[name] = dict(items=len(sizes), candidates=sum(sizes))
    return dict(weights=sha(files.weights), **counts)


def choose(scores, lengths, mean):
    need(
        len(scores) == len(lengths) >= 2 and all(math.isfinite(x) and x <= 0 for x in scores),
        'Invalid scores',
    )
    return max(range(len(scores)), key=lambda i: scores[i] / lengths[i] if mean else scores[i])


def analyze(name, rows, tok):
    pilot = name == 'pilot'
    scorer = legacy_scorer()
    base = (FOLDER / (name + '.jsonl')).read_bytes().splitlines()
    totals = Counter()
    sources = defaultdict(Counter)
    families = defaultdict(Counter)
    before, after = [], []
    pilot_ids = {(t['source'], t['id']) for t in load_tasks(PILOT)}
    subsets = defaultdict(Counter)
    it = iter(rows)
    for task, line in zip(load_tasks(SUITES[name]), base, strict=True):
        prior = json.loads(line)
        identity = (task['source'], task['id'])
        need((prior['source'], prior['id']) == identity, 'Journal identity')
        metric = grade(task, prior['text'], scorer) if pilot else score(task, name, prior, scorer)
        need(prior['metrics'] == metric, 'Baseline score mismatch')
        old = metric.get('correct')
        before.append(old)
        new = old
        stats = Counter(attempted=1, scored=int(old is not None), greedy=int(bool(old)))
        answers = candidates(task)
        if answers:
            row = next(it)
            need((row['source'], row['id']) == identity, 'Selection order')
            lengths = [len(t) for _, t in encode(tok, task, pilot)]

            def correct(i):
                if pilot:
                    return grade(task, 'Final answer: ' + answers[i], scorer)['correct']
                return score(
                    task, name, dict(text=answers[i], tokens=lengths[i] - 1, stop='special_token'), scorer
                )['correct']

            need(sum(correct(i) for i in range(len(answers))) == 1, 'Ambiguous grading')
            index = choose(row['scores'], lengths, True)
            new = correct(index)
            stats.update(
                choices=1,
                greedy_choices=int(old),
                selected_choices=int(new),
                first=int(correct(0)),
                sum_choices=int(correct(choose(row['scores'], lengths, False))),
                expected_uniform=1 / len(answers),
            )
        after.append(new)
        stats['correct'] = int(bool(new))
        subsets['pilot_items' if identity in pilot_ids else 'other_items'].update(stats)
        for group in (totals, sources[task['source']], families[EVALUATION_SOURCE_FAMILY[task['source']]]):
            group.update(stats)
    need(next(it, None) is None and totals['choices'] == len(rows), 'Extra scores')
    need(totals['greedy'] == read(REFERENCE)[name]['totals']['correct'], 'Baseline drift')
    need(subsets['pilot_items']['scored'] == 43, 'Missing pilot items')
    return dict(
        totals=totals, by_source=sources, by_family=families, paired=pairs(before, after), subsets=subsets
    )


def report(run, plan, timings):
    info = read(run / 'rank.json')
    need(sha(run / 'scores.json') == info['sha256'] and prepare(run) == plan['coverage'], 'Evidence drift')
    tok = load_tokenizer(model_files())
    probe = info['decode']
    samples = probe['seconds']
    need(
        all(
            len(samples[k]) == 3 and all(math.isfinite(x) and x > 0 for x in samples[k])
            for k in ('serial', 'batched')
        )
        and probe['median_ratio'] == median(samples['serial']) / median(samples['batched'])
        and probe['rows'] == 8
        and probe['steps'] == 32
        and len(probe['identical_rows']) == 6
        and all(type(n) is int and 0 <= n <= 8 for n in probe['identical_rows']),
        'Invalid speed probe',
    )
    raw = read(run / 'scores.json')
    result = {name: analyze(name, raw[name], tok) for name in SUITES}
    full = result['original']['totals']
    passed = (
        all(v['totals']['correct'] > v['totals']['greedy'] for v in result.values())
        and full['selected_choices'] > full['expected_uniform']
    )
    return dict(**result, replication_eligible=passed, performance=info)
