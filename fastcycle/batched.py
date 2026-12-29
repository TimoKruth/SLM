"""Reproduce the selection policy end to end on the unmodified September model."""

from collections import Counter, defaultdict

from benchmark_eval.pilot import DEV_SHA256, select
from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import grade, legacy_scorer, load_tasks
from screening.policy import score
from screening.prepare import CHECKPOINT, CHECKPOINT_SHA256, DEV, MODEL, need
from slm.artifacts import load_tokenizer, resolve_model, validate_weights
from slm.breadth import EVALUATION_SOURCE_FAMILY
from tools.diagnose_reference_pilot import DEV_JOURNAL, EARLIER, journal
from tools.screen_report import pairs, read

from .selection import PILOT, candidates, choose, encode

RECIPE = dict(
    seconds=900, phases=['development'], batch=8, context=1024, output=256, parent=CHECKPOINT_SHA256
)
OLD = EARLIER / 'results.jsonl'


def worker(phase):
    return 'fastcycle.batch_worker'


def model_files():
    return resolve_model(MODEL, CHECKPOINT.parent.name)


def inputs(run):
    return [
        ROOT / 'reports/batched-2026-12-29/PROTOCOL.md',
        ROOT / 'tools/diagnose_reference_pilot.py',
        ROOT / 'wording/design.py',
        DEV,
        PILOT,
        OLD,
        *model_files().inputs,
        *(
            ROOT / 'fastcycle' / name
            for name in [
                'execute.py',
                'batch_worker.py',
                'decoding.py',
                'selection.py',
                'select_worker.py',
                'alignment.py',
                'align_data.py',
            ]
        ),
    ]


def prompt_ids(tok, task):
    return tok.encode('<bos><question>\n' + task['prompt'] + '\n<answer>\n').ids


def prepare(run):
    files = model_files()
    need(sha(files.weights) == CHECKPOINT_SHA256 and validate_weights(files) == 97536768, 'Checkpoint drift')
    need(sha(DEV) == DEV_SHA256 and sha(OLD) == DEV_JOURNAL, 'Dataset or journal drift')
    tasks = load_tasks(DEV)
    need(select(tasks) == load_tasks(PILOT), 'Pilot mismatch')
    tok = load_tokenizer(files)
    choices = sum(bool(candidates(t)) for t in tasks)
    max_length = max(len(prompt_ids(tok, t)) for t in tasks)
    need(len(tasks) == 1269 and choices == 393 and max_length + 256 <= 1024, 'Invalid coverage')
    return dict(choices=choices, greedy=len(tasks) - choices, max_prompt=max_length)


def groups(tasks, tok):
    buckets = defaultdict(list)
    for i, t in enumerate(tasks):
        if not candidates(t):
            buckets[t['source']].append((i, prompt_ids(tok, t)))
    size = RECIPE['batch']
    for bucket in buckets.values():
        bucket.sort(key=lambda pair: len(pair[1]))
        for i in range(0, len(bucket), size):
            yield bucket[i : i + size]


def report(run, plan, timings):
    info = read(run / 'development.json')
    raw = run / 'answers.jsonl'
    need(sha(raw) == info['sha256'], 'Answer drift')
    tasks = load_tasks(DEV)
    tok = load_tokenizer(model_files())
    old = journal(OLD, DEV_JOURNAL, tasks)
    rows = journal(raw, info['sha256'], tasks)
    scorer = legacy_scorer()
    pilot = {(t['source'], t['id']) for t in load_tasks(PILOT)}
    totals = Counter()
    native = Counter()
    sources = defaultdict(Counter)
    families = defaultdict(Counter)
    before, after = [], []
    for task, prior, row in zip(tasks, old, rows, strict=True):
        source = task['source']
        previous = dict(text=prior['generated'], tokens=prior['generated_tokens'], stop=prior['stop_reason'])
        baseline = score(task, 'original', previous, scorer).get('correct')
        metric = score(task, 'original', row, scorer)
        need(row['metrics'] == metric, 'Wrong score')
        result = metric.get('correct')
        stats = Counter(
            attempted=1,
            scored=int(result is not None),
            correct=int(bool(result)),
            baseline=int(bool(baseline)),
            tokens=row['tokens'],
        )
        answers = candidates(task)
        if answers:
            lengths = [len(t) for _, t in encode(tok, task, False)]
            selected = choose(row['scores'], lengths, True)
            need(
                row['text'] == answers[selected]
                and row['tokens'] == lengths[selected] - 1
                and row['stop'] == 'selected',
                'Wrong selection',
            )
            stats.update(
                choices=1,
                selected_correct=int(result),
                previous_choices=int(baseline),
                uniform=1 / len(answers),
            )
        else:
            ids = row['ids']
            need(
                len(ids) == row['tokens'] <= 256
                and tok.decode(ids) == row['text']
                and row['stop'] == ('token_limit' if len(ids) == 256 else 'special_token'),
                'Bad decode',
            )
            stats.update(
                generated=1,
                changed_text=int(row['text'] != previous['text']),
                changed_grade=int(result != baseline),
                cutoffs=int(len(ids) == 256),
            )
        for group in (totals, sources[source], families[EVALUATION_SOURCE_FAMILY[source]]):
            group.update(stats)
        before.append(baseline)
        after.append(result)
        if (source, task['id']) in pilot:
            g = grade(task, row['text'], scorer)['correct']
            b = grade(task, previous['text'], scorer)['correct']
            native.update(attempted=1, scored=int(g is not None), correct=int(bool(g)), baseline=int(bool(b)))
    need(
        totals['scored'] == 1064
        and totals['choices'] == 393
        and native['scored'] == 43
        and len(sources) == 46,
        'Coverage drift',
    )
    return dict(
        totals=totals,
        by_source=sources,
        by_family=families,
        paired=pairs(before, after),
        native_pilot=native,
        performance=info,
    )
