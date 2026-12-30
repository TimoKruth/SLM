"""Post hoc comparison of filtered and interleaved training exposure, without inference."""

import json
import random
from collections import Counter, defaultdict

from benchmark_eval.storage import sha
from benchmark_eval.tasks import legacy_scorer
from fastcycle import learning_data as data
from fastcycle import study_filter as study
from fastcycle.learning_batches import table, unpack
from fastcycle.study_compact import outputs
from fastcycle.study_exam import development
from fastcycle.study_grounding_eval import breadth
from fastcycle.study_joint import parent
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

RUN = study.ROOT / 'runs/filter-2026-12-30'
PUBLISHED = study.first.REPORTS / 'filter.json'


def drift(a, b):
    """Minimum count of replacements between equal-size multisets."""
    need(sum(a.values()) == sum(b.values()), 'Exposure size changed')
    return sum((a - b).values())


def predictions(folder, k, item, expected):
    tasks = development()
    rows, _ = outputs(folder / k / 'development.jsonl', 1021, item['dev'])
    stats, hits = breadth(tasks, rows, legacy_scorer())
    answers = defaultdict(Counter)
    for (task, _), row, hit in zip(tasks, rows, hits, strict=True):
        if row['method'] == 'option':
            answers[task['source']].update(questions=1, correct=hit)
    need(
        stats['correct'] == expected['correct']
        and sum(v['correct'] for v in answers.values()) == expected['by_route']['option']['correct'],
        'Changed development counts',
    )
    return answers


def compare(pool, clean, seed, i, prior, current):
    import numpy as np

    rng = random.Random(seed + 2)
    seeds = {k: rng.getrandbits(64) for k in sorted(clean)}
    sources = defaultdict(dict)
    for name in ('filter', 'clean'):
        is_clean = name == 'clean'
        root = study.PRIOR if is_clean else RUN
        report = prior if is_clean else current
        key = name + str(i)
        answers = predictions(root, key, report['training'][key], report['metrics'][key])
        if is_clean:
            records = table('clean', seed)
        else:
            path = RUN / 'data' / f'filter-{seed}.npz'
            need(sha(path) == current['coverage']['seeds'][str(seed)]['sha256'], 'Changed input')
            with np.load(path, allow_pickle=False) as f:
                records = dict(f)
        streams = {
            k: data.sampler(clean[k], random.Random(s), is_clean)
            for k, s in seeds.items()
            if k[0] == 'option'
        }
        groups = defaultdict(set)
        prompts = defaultdict(Counter)
        labels = defaultdict(Counter)
        positions = defaultdict(Counter)
        for step, slots in enumerate(data.draw_slots(pool, clean, seed)):
            if slots[0][0] != 'option':
                continue
            xs, ys = unpack(records, 'option', step)
            for slot, x, y in zip(slots, xs, ys, strict=True):
                _, src, _ = slot
                encoded, target, g, prompt, *_ = next(streams[slot])
                # End positions are indexed in the original coordinates.
                n = len(encoded.options)
                order = np.argsort(y[1 : 1 + n]).tolist()
                ids, ends = encoded.ordered(order)
                need([target, *ends] == y.tolist() and x[x > 0].tolist() == ids, 'Queue replay mismatch')
                groups[src].add(g)
                prompts[src][prompt] += 1
                labels[src][target] += 1
                positions[src][order.index(target)] += 1
        for src, counts in prompts.items():
            sources[src][name] = dict(
                groups=len(groups[src]),
                prompts=counts,
                labels=labels[src],
                positions=positions[src],
                dev=answers.get(src, dict(questions=0, correct=0)),
            )
    result = {}
    for src, arms in sources.items():
        a, b = arms['filter'], arms['clean']
        n = sum(a['prompts'].values())
        need(n == prior['coverage']['seeds'][str(seed)]['draws']['option'][src], 'Changed source')
        result[src] = dict(
            examples=n,
            groups=[a['groups'], b['groups']],
            prompt_replacements=drift(a['prompts'], b['prompts']),
            label_replacements=drift(a['labels'], b['labels']),
            position_replacements=drift(a['positions'], b['positions']),
            dev_questions=a['dev']['questions'],
            correct=[a['dev']['correct'], b['dev']['correct']],
        )
    need(sum(v['dev_questions'] for v in result.values()) == 723, 'Missing choice source')
    return result


def main():
    study.first.prepare(RUN)
    pool, _, answers, counts = data.collect(load_tokenizer(parent()))
    clean = data.curate(pool, answers, counts)
    prior = read(study.PUBLISHED)
    current = read(PUBLISHED)
    need(
        counts == prior['coverage']['filters'] and current['coverage']['source'] == sha(study.PUBLISHED),
        'Unexpected filters or baseline',
    )
    rows = {str(i): compare(pool, clean, seed, i, prior, current) for i, seed in enumerate(data.SEEDS, 1)}
    print(
        json.dumps(dict(filter_report=sha(PUBLISHED), seeds=rows), indent=2, sort_keys=True, allow_nan=False)
    )


if __name__ == '__main__':
    main()
