"""Private challenge inference. No answer key needed for any of the three SLM passes."""

import json
from collections import Counter, defaultdict

from benchmark_eval.pilot import DEV_SHA256, select
from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import legacy_scorer, load_tasks, prompt_for
from screening.policy import score
from screening.prepare import CHECKPOINT_SHA256, DEV, need
from slm.artifacts import load_tokenizer, resolve_model, validate_weights
from slm.breadth import EVALUATION_SOURCE_FAMILY
from tools.diagnose_reference_pilot import DEV_JOURNAL, EARLIER, journal
from tools.screen_report import pairs, read

from .adapter import displayed, split_request
from .evidence import SOURCES, files
from .study_transfer import parent

EXAM = ROOT / 'runs/challenge-2026-12-29'
SUITE = EXAM / 'requests.json'
TRAIN = ROOT / 'runs/transfer-2026-12-29'
BASE = EARLIER / 'results.jsonl'
ARMS = ['original', 'assisted', 'candidate']
RECIPE = dict(
    seconds=1200,
    phases=['challenge'],
    arms=ARMS,
    task_seconds=240,
    output=256,
    requests='a6cd9ad965695f9dd553269b3971dac16a6c79994eab533d59d474a10d1abbc3',
    original=CHECKPOINT_SHA256,
    candidate='9608aa9defbabe098512d3cbac35b2fc7d30e18609a902887a9b234863ba6c8e',
)


def worker(phase):
    return 'fastcycle.exam_worker'


def candidate():
    return resolve_model(TRAIN / 'candidate', 'checkpoint-0001000')


def inputs(run):
    result = [
        ROOT / 'fastcycle' / name
        for name in (
            'campaign.py',
            'adapter.py',
            'calculation.py',
            'decoding.py',
            'select_worker.py',
            'selection.py',
            'evidence.py',
            'alignment.py',
            'align_data.py',
            'study_transfer.py',
            'exam_worker.py',
        )
    ]
    for source in SOURCES:
        result.extend(files(source))
    return result + [
        ROOT / 'wording/design.py',
        ROOT / 'tools/diagnose_reference_pilot.py',
        ROOT / 'reports/transfer-2026-12-29/PROTOCOL.md',
        SUITE,
        EXAM / 'seal.json',
        DEV,
        BASE,
        run / 'development.json',
        *parent().inputs,
        *candidate().inputs,
    ]


def development():
    tasks = load_tasks(DEV)
    retired = {(t['source'], t['id']) for t in select(tasks)}
    old = journal(BASE, DEV_JOURNAL, tasks)
    selected = [
        (t, r)
        for t, r in zip(tasks, old, strict=True)
        if t['kind'] != 'external' and (t['source'], t['id']) not in retired
    ]
    need(len(retired) == 52 and len(selected) == 1021 and sha(DEV) == DEV_SHA256, 'Development drift')
    return selected


def contract(prompt):
    body, rule = prompt.rsplit('\n\n', 1)
    choices = displayed(body)
    need(
        rule
        == (
            'Reply only with the letter of the correct option.'
            if choices
            else 'Reply only with the answer (one name or integer, no units).'
        ),
        'Unknown request',
    )
    return prompt_for(dict(kind='text', prompt=body))


def prepare(run):
    need(sha(SUITE) == RECIPE['requests'] == read(EXAM / 'seal.json')['requests'], 'Changed requests')
    for name, f in [('original', parent()), ('candidate', candidate())]:
        need(
            sha(f.weights) == RECIPE[name]
            and validate_weights(f) == 97536768
            and sha(f.tokenizer) == sha(parent().tokenizer),
            'Model drift',
        )
    tok = load_tokenizer(parent())
    tasks = load_tasks(SUITE)
    dev = [t['prompt'] for t, _ in development()]
    write(run / 'development.json', dev)
    prompts = [t['prompt'] for t in tasks]
    converted = [contract(p) for p in prompts]
    choices = sum(bool(displayed(split_request(p)[0])) for p in converted)
    maximum = max(
        len(tok.encode('<bos><question>\n' + p + '\n<answer>\n').ids) for p in prompts + converted + dev
    )
    need(len(tasks) == 520 and choices == 360 and maximum + 256 <= 1024, 'Invalid coverage')
    return dict(maximum=maximum, choices=choices, exam=len(tasks), development=len(dev))


def rows(run, arm, total):
    meta = read(run / 'journals.json')[arm]
    path = run / (arm + '.jsonl')
    need(sha(path) == meta['sha256'], 'Journal changed')
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    need(
        len(records) == total
        and all(
            r['index'] == i
            and 0 <= r['tokens'] <= 256
            and r['cutoff'] == (r['tokens'] == 256)
            and 0 <= r['seconds'] < 240
            for i, r in enumerate(records)
        ),
        'Bad records',
    )
    return records


def report(run, plan, timings):
    for arm in ARMS:
        rows(run, arm, 520)
    scorer = legacy_scorer()
    families = defaultdict(Counter)
    old, new = [], []
    for (task, prior), r in zip(development(), rows(run, 'diagnostic', 1021), strict=True):

        def evaluate(text, tokens, stop):
            return score(task, 'original', dict(text=text, tokens=tokens, stop=stop), scorer)['correct']

        a = evaluate(prior['generated'], prior['generated_tokens'], prior['stop_reason'])
        b = evaluate(r['text'], r['tokens'], 'token_limit' if r['cutoff'] else 'special_token')
        old.append(a)
        new.append(b)
        families[EVALUATION_SOURCE_FAMILY[task['source']]].update(tasks=1, original=a, candidate=b)
    return dict(
        journals=read(run / 'journals.json'),
        development=dict(original=sum(old), candidate=sum(new), by_family=families, paired=pairs(old, new)),
    )
