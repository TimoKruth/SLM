"""Replay a fixed two-checkpoint inference policy. Do not select answers using task keys."""

import json
from collections import Counter

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import grade, legacy_scorer, load_tasks, prompt_for
from screening.prepare import DEV, need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from .adapter import displayed, final, split_request
from .selection import choose, encode
from .study_adapter import model_files, suites


def replay():
    pilot, _ = suites()
    ids = {(t['source'], t['id']) for t in pilot}
    greedy = ROOT / 'runs/screen-2026-12-29/B/original.jsonl'
    ranked = ROOT / 'runs/selection-2026-12-29/scores.json'
    need(
        sha(greedy)
        == read(ROOT / 'reports/screen-2026-12-29/aggregate.json')['arms']['B']['original']['journal_sha256'],
        'B journal changed',
    )
    need(
        sha(ranked) == read(ROOT / 'reports/selection-2026-12-29/aggregate.json')['performance']['sha256'],
        'F scores changed',
    )
    tok = load_tokenizer(model_files())
    options = iter(read(ranked)['original'])
    scorer = legacy_scorer()
    totals = {'pilot': Counter(), 'other': Counter()}
    for task, line in zip(load_tasks(DEV), greedy.read_bytes().splitlines(), strict=True):
        row = json.loads(line)
        key = (task['source'], task['id'])
        need((row['source'], row['id']) == key, 'Order changed')
        prompt, contract = split_request(prompt_for(task))
        choices = displayed(prompt) if contract else []
        if choices:
            item = next(options)
            need((item['source'], item['id']) == key, 'Option task drift')
            index = choose(item['scores'], [len(t) for _, t in encode(tok, task, False)], True)
            _, text, full = choices[index]
            value = full if 'letter followed by' in contract else text
        else:
            value = row['text']
        metric = grade(task, final(value, contract), scorer)['correct']
        group = totals['pilot' if key in ids else 'other']
        group.update(
            attempted=1,
            scored=int(metric is not None),
            correct=int(bool(metric)),
            choice=int(bool(choices)),
            choice_correct=int(bool(choices) and bool(metric)),
        )
    need(
        next(options, None) is None and totals['pilot']['scored'] == 43 and totals['other']['scored'] == 1021,
        'Coverage drift',
    )
    return totals


if __name__ == '__main__':
    print(json.dumps(replay(), indent=2, sort_keys=True))
