"""Read-only attribution checks on the December pilot and September development journals."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from benchmark_eval.audit import audit
from benchmark_eval.pilot import DEV, DEV_SHA256, PROFILES, select
from benchmark_eval.storage import sha
from benchmark_eval.tasks import extract, grade, legacy_scorer, load_tasks, normalized, number, prompt_for
from slm.breadth import EVALUATION_SOURCE_FAMILY

ROOT = Path(__file__).resolve().parents[1]
READY = ROOT / 'runs/dev-pilot-2026-12-28/ready'
EARLIER = ROOT / 'runs/fresh47-97m-2026-09-16/evaluations/final-dev'
REPORTS = ROOT / 'reports'
# Recorded during this diagnosis. The September publication pins source totals and protocol.
DEV_JOURNAL = 'd73aecaeca013d0534186bbb65328a6075d1453095db1c54572d8813489b0618'


def read(path):
    return json.loads(path.read_bytes())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def journal(path, digest, tasks):
    content = path.read_bytes()
    require(hashlib.sha256(content).hexdigest() == digest, 'Journal digest mismatch')
    rows = [json.loads(line) for line in content.splitlines()]
    require(len(rows) == len(tasks), 'Incomplete journal')
    for row, task in zip(rows, tasks, strict=True):
        require((row['source'], row['id']) == (task['source'], task['id']), 'Task order mismatch')
    return rows


def windows(text, size):
    words = re.findall(r'\w+', text.casefold())
    return Counter(tuple(words[i : i + size]) for i in range(len(words) - size + 1))


def repeats(text):
    return max(windows(text, 6).values(), default=0) >= 5


def echoes(task, text):
    suffix = prompt_for(task)[len(task['prompt']) :]
    unique = windows(suffix, 5).keys() - windows(task['prompt'], 5).keys()
    return bool(unique.intersection(windows(text, 5)))


def without_leading_instruction(task, text):
    """Fixed diagnostic only. Remove one literal prefix without consulting the answer."""
    prefix = 'You may explain your reasoning. '
    if prompt_for(task)[len(task['prompt']) :].lstrip().startswith(prefix):
        return text.removeprefix(prefix)
    return text


def equivalent_form(task, text):
    """Flag narrow review candidates only. Never assign credit or search prose for answers."""
    value = extract(text)
    if not value:
        return None
    source = task['source']
    reference = task['reference']
    if source == 'gsm8k':
        target = number(reference.rsplit('####', 1)[-1])
        if target is not None and number(value) == target:
            return 'equal_decimal'
    if source == 'triviaqa' and normalized(value) in map(normalized, task['legacy'].get('aliases', [])):
        return 'listed_alias'
    # Accept only an unambiguous consecutive list at the very end of the question.
    match = re.search(r'(?:^|\n)(A\. [^\n]+(?:\n[A-Z]\. [^\n]+)+)\Z', task['prompt'].rstrip())
    answer = re.fullmatch(r'([A-Z])(?:[.)](?:\s+(.+))?)?', value)
    if not match or not answer:
        return None
    lines = match[1].splitlines()
    if any(line[0] != chr(65 + i) for i, line in enumerate(lines)):
        return None
    options = [normalized(line[3:]) for line in lines]
    index = ord(answer[1]) - 65
    if index >= len(options) or len(set(options)) != len(options):
        return None
    if answer[2] and normalized(answer[2]) != options[index]:
        return None
    if source == 'qasc':
        reference = reference.rsplit('Answer:', 1)[-1]
    if options[index] == normalized(reference):
        return 'letter_and_text' if answer[2] else 'letter_only'
    return None


def development(tasks, rows, scorer):
    totals = defaultdict(Counter)
    for task, row in zip(tasks, rows, strict=True):
        require(row['expected'] == task['reference'] and row['token_budget'] == 256, 'Development drift')
        if task['kind'] == 'external':
            require(row.get('correct') is None, 'Unexpected external grade')
            continue
        correct = scorer(task['legacy'], row['generated'])['correct']
        require(correct == row['correct'], 'Development grade mismatch')
        cutoff = row['stop_reason'] == 'token_limit'
        totals[task['source']].update(
            scored=1,
            correct=int(correct),
            cutoffs=int(cutoff),
            repetitive_cutoffs=int(cutoff and repeats(row['generated'])),
        )
    return totals


def diagnose():
    pilot = read(REPORTS / 'reference-pilot-2026-12-28/aggregate.json')
    earlier = read(REPORTS / 'fresh47-2026-09-18/aggregate.json')['evaluations']['dev']
    protocol = read(EARLIER / 'protocol.json')
    require(protocol == earlier['protocol'] and protocol['partition'] == 'dev', 'Unexpected partition')
    require(sha(DEV) == protocol['suite_sha256'] == DEV_SHA256, 'Development suite mismatch')
    require(sha(READY / 'pilot.json') == pilot['suite_sha256'], 'Pilot suite mismatch')
    dev = load_tasks(DEV)
    tasks = select(dev)
    require(tasks == load_tasks(READY / 'pilot.json'), 'Pilot sample changed')
    scorer = legacy_scorer()
    previous = journal(EARLIER / 'results.jsonl', DEV_JOURNAL, dev)
    totals = development(dev, previous, scorer)
    families = defaultdict(Counter)
    for source, stats in earlier['summary']['by_source'].items():
        require(all(stats[k] == totals[source][k] for k in ('scored', 'correct')), 'Source totals differ')
        if stats['scored']:
            families[EVALUATION_SOURCE_FAMILY[source]].update(totals[source])
    saved = {(r['source'], r['id']): r for r in previous}
    runs = {}
    candidates = {}
    for model in PROFILES:
        run = READY / model
        evidence = pilot['models'][model]
        result = audit(run, evidence['plan_sha256'])
        require(result['generation_coverage_complete'] and result['status'] == 'completed', 'Partial pilot')
        plan = read(run / 'plan.json')
        require(plan['inputs'][plan['suite']] == pilot['suite_sha256'], 'Different pilot suite')
        if model == 'slm97m':
            require(
                plan['inputs'][plan['checkpoint']] == protocol['checkpoint_sha256'], 'Different checkpoint'
            )
        runs[model] = journal(run / 'responses.jsonl', evidence['journal_sha256'], tasks)
        matches = defaultdict(Counter)
        for task, row in zip(tasks, runs[model], strict=True):
            if row['grade']['correct'] is False:
                flag = equivalent_form(task, row['text'])
                if flag:
                    matches[flag][task['source']] += 1
        candidates[model] = matches

    paired = Counter()
    checks = Counter()
    groups = defaultdict(Counter)
    for i, task in enumerate(tasks):
        source = task['source']
        old = saved[source, task['id']]
        new = runs['slm97m'][i]
        text = new['text']
        if task['kind'] == 'external':
            require(prompt_for(task) == task['prompt'], 'External prompt changed')
            checks['external_same_text'] += text == old['generated']
            checks['external_total'] += 1
            continue
        before, after = old['correct'], new['grade']['correct']
        if before == after:
            paired['both_correct' if after else 'both_missed'] += 1
        else:
            paired['original_only' if before else 'pilot_only'] += 1
        checks['same_text'] += text == old['generated']
        checks['explicit_final_line'] += bool(re.search(r'^\s*Final answer:', text, re.I | re.M))
        checks['original_changed_by_pilot_grader'] += (
            grade(task, old['generated'], scorer)['correct'] != before
        )
        checks['pilot_changed_by_original_grader'] += scorer(task['legacy'], text)['correct'] != after
        checks['both_below_256'] += max(old['generated_tokens'], new['generated_tokens']) < 256
        if before != after:
            checks['flips_below_256'] += max(old['generated_tokens'], new['generated_tokens']) < 256
        if after:
            continue
        if new['stop_reason'] == 'context_limit':
            kind = 'repetitive_cutoff' if repeats(text) else 'other_cutoff'
        elif echoes(task, text):
            kind = 'instruction_overlap'
            stripped = without_leading_instruction(task, text)
            checks['correct_after_literal_prefix_removal'] += grade(task, stripped, scorer)['correct']
        else:
            kind = 'other_miss'
        groups[kind][source] += 1
        checks['original_correct_among_' + kind] += before
        checks['both_qwen_correct_among_' + kind] += all(
            runs[m][i]['grade']['correct'] for m in ('qwen38', 'qwen4')
        )
    return dict(
        development_journal_sha256=DEV_JOURNAL,
        pilot_sha256=pilot['suite_sha256'],
        checkpoint_sha256=protocol['checkpoint_sha256'],
        matched=paired,
        checks=checks,
        pilot_misses_by_source=groups,
        review_candidates_by_source=candidates,
        original_development_by_family=families,
        original_math_by_source={
            s: t for s, t in totals.items() if EVALUATION_SOURCE_FAMILY[s] == 'mathematics'
        },
    )


if __name__ == '__main__':
    print(json.dumps(diagnose(), indent=2, sort_keys=True))
