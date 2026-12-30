"""Audit four deployments including cross-route isolation and compact drift."""

import json
from collections import Counter

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import legacy_scorer
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import pairs, read

from . import study_compact as compact
from .option_inference import select
from .options import parse_options
from .study_exam import development
from .study_grounding_eval import breadth
from .study_joint import parent
from .study_reader_eval import baseline, reading

REPORTS = ROOT / 'reports/overnight-2026-12-30'
COMPACT = ROOT / 'runs/compact-2026-12-30'
SOURCES = {'short': 'fallback', 'choice': 'consistency'}
RUNS = {name: ROOT / f'runs/{study}-2026-12-30' for name, study in SOURCES.items()}
ARMS = ['fp32-short', 'int8-short', 'fp32-both', 'int8-both']
RECIPE = dict(seconds=420, phases=['composition'], arms=ARMS, depth=4, max_batch=8)


def worker(phase):
    return 'fastcycle.composition_worker'


def weights(mode):
    return compact.speed.serial.WEIGHTS if mode == 'fp32' else COMPACT / mode / 'compact.safetensors'


def adapter(name):
    return RUNS[name] / 'adapter/adapter.safetensors'


def inputs(run):
    result = compact.inputs(run) + [
        ROOT / 'fastcycle/study_compact.py',
        ROOT / 'fastcycle/route_adapter.py',
        ROOT / 'fastcycle/composition_worker.py',
        REPORTS / 'COMPOSITION.md',
        REPORTS / 'compact.json',
        weights('int8'),
        COMPACT / 'status.json',
    ]
    for mode in ('fp32', 'int8'):
        result.extend(COMPACT / mode / (section + '.jsonl') for section in ('breadth', 'free'))
    for name, study in SOURCES.items():
        result.extend([adapter(name), REPORTS / (study + '.json')])
        result.extend(
            RUNS[name] / file for file in ('status.json', 'plan.json', 'prompts.json', 'answers.jsonl')
        )
    return result


def prepare(run):
    coverage = compact.prepare(run)
    base = read(REPORTS / 'compact.json')
    need(
        read(COMPACT / 'status.json')['status'] == 'completed' and not (COMPACT / 'STOP').exists(),
        'Closed compact model',
    )
    modes = {}
    for mode in ('fp32', 'int8'):
        modes[mode] = sha(weights(mode))
        need(modes[mode] == base['journals'][mode]['weights'], 'Wrong weights')
        for section in coverage['items']:
            need(
                sha(COMPACT / mode / (section + '.jsonl')) == base['journals'][mode][section]['sha256'],
                'Changed base outputs',
            )
    adapters = {}
    for name, study in SOURCES.items():
        folder = RUNS[name]
        evidence = read(REPORTS / (study + '.json'))
        adapters[name] = sha(adapter(name))
        need(
            read(folder / 'status.json')['status'] == 'completed'
            and not (folder / 'STOP').exists()
            and sha(folder / 'plan.json') == evidence['plan_sha256']
            and read(folder / 'plan.json')['recipe']['endpoint'] == modes['fp32']
            and adapters[name] == evidence['training']['weights']
            and sha(folder / 'answers.jsonl') == evidence['training']['answers'],
            'Wrong adapter',
        )
    return dict(items=coverage['items'], modes=modes, adapters=adapters)


def serial(dev, base, tok, both):
    result = base.copy()
    for name, method in [('short', 'causal'), ('choice', 'option')]:
        if name == 'choice' and not both:
            continue
        indices = [i for i, r in enumerate(base) if r['method'] == method]
        prompts = [dev[i][0]['prompt'] for i in indices]
        need(prompts == read(RUNS[name] / 'prompts.json'), 'Wrong serial order')
        lines = (RUNS[name] / 'answers.jsonl').read_bytes().splitlines()
        for j, (index, line) in enumerate(zip(indices, lines, strict=True)):
            row = json.loads(line)
            need(row['index'] == j, 'Serial drift')
            if method == 'option':
                options = parse_options(prompts[j])
                text = options.answers[select(row['scores'], len(options.answers), 'mean')]
                length = len(tok.encode(text).ids)
            else:
                text, length = row['generated'], row['generated_tokens']
            result[index] = dict(
                generated=text,
                generated_tokens=length,
                method=method,
                stop_reason='token_limit' if length == 256 else 'complete',
            )
    return result


def compare(before, after, allowed):
    changes = Counter()
    for a, b in zip(before, after, strict=True):
        need(a['method'] == b['method'], 'Route drift')
        if a != b:
            need(a['method'] in allowed, 'Unintended route change')
            changes[a['method']] += 1
    return changes


def report(run, plan, timings):
    journals = read(run / 'journals.json')
    need(set(journals) == set(ARMS), 'Missing configuration')
    tok = load_tokenizer(parent())
    dev = development()
    score = legacy_scorer()
    examples = read(baseline.TRAIN / 'pairs.json')
    keys = read(baseline.TRAIN / 'keys.json')
    base = read(REPORTS / 'compact.json')['journals']
    metrics = {}
    hits = {}
    count = plan['coverage']['items']
    originals = {
        mode: {
            k: compact.outputs(COMPACT / mode / (k + '.jsonl'), v, base[mode][k])[0] for k, v in count.items()
        }
        for mode in ('fp32', 'int8')
    }
    for mode, sections in originals.items():
        _, hits[mode] = breadth(dev, sections['breadth'], score)
    for arm in ARMS:
        mode, configuration = arm.split('-')
        both = configuration == 'both'
        allowed = {'causal', 'option'} if both else {'causal'}
        sections = {
            k: compact.outputs(run / arm / (k + '.jsonl'), v, journals[arm][k]) for k, v in count.items()
        }
        rows, seconds = sections['breadth']
        free, passage_seconds = sections['free']
        compare(originals[mode]['free'], free, set())
        changes = compare(originals[mode]['breadth'], rows, allowed)
        summary, hits[arm] = breadth(dev, rows, score)
        passages, _, _ = reading(examples, keys, free, tok)
        expected = serial(dev, originals['fp32']['breadth'], tok, both)
        metrics[arm] = dict(
            breadth=summary,
            reading=passages,
            changed_vs_same_precision=changes,
            changed_vs_serial_fp32=compare(expected, rows, {'causal', 'span', 'option'}),
            broad_seconds=round(seconds, 4),
            passage_seconds=round(passage_seconds, 4),
            paired_vs_base=pairs(hits[mode], hits[arm]),
            paired_vs_fp32=pairs(hits['fp32'], hits[arm]),
        )
    return dict(coverage=plan['coverage'], metrics=metrics, journals=journals)
