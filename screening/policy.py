"""Extend the pinned pilot policy to the two additional development layouts."""

import re
from collections import Counter

from benchmark_eval.tasks import extract, normalized
from prompt_study.policy import assess, diagnostics, options, reference, render

PROMPTS = ('original', 'revised')


def layout(task):
    """Return a grading view. Keep the question actually shown to the model unchanged."""
    prompt = task['prompt']
    legacy = task['legacy']
    if task['source'] == 'arc' and re.search(r'\n1\. [^\n]+\n2\. ', prompt):
        head, *lines = prompt.rsplit('\n', 4)
        if len(lines) != 4 or not all(line.startswith(f'{i}. ') for i, line in enumerate(lines, 1)):
            raise ValueError('Ambiguous numeric labels')
        prompt = head + '\n' + '\n'.join(chr(65 + i) + line[1:] for i, line in enumerate(lines))
        return dict(task, prompt=prompt, numeric_labels=True)
    if task['source'] == 'medqa' and prompt.endswith('\n"'):
        choices = legacy['choices']
        if not choices[-1].endswith('\n"'):
            raise ValueError('Inconsistent MedQA option ending')
        legacy = dict(legacy, choices=[*choices[:-1], choices[-1][:-2]])
        return dict(task, prompt=prompt[:-2], legacy=legacy, reference=task['reference'].removesuffix('\n"'))
    return task


def question(task, style):
    if task['kind'] == 'external' or style == 'original':
        return task['prompt']
    if style != 'revised':
        raise ValueError('Invalid prompt')
    view = layout(task)
    if view is not task:
        options(view)
        return task['prompt'] + '\n\nGive only the exact option text.'
    return render(task, style)


def score(task, style, row, scorer):
    text = row['text']
    stats = Counter(
        attempted=1,
        tokens=row['tokens'],
        cutoffs=int(row['stop'] == 'token_limit'),
        empty=int(not text.strip()),
    )
    if task['kind'] == 'external':
        stats['unscored'] = 1
        return stats
    view = layout(task)
    value = extract(text)
    if view.get('numeric_labels') and value:
        choices = options(view)
        label = re.fullmatch(r'([1-4])(?:[.)]\s*(.*))?', value)
        if normalized(value) in choices:
            selected = choices.index(normalized(value))
        elif label and (not label[2] or normalized(label[2]) == choices[int(label[1]) - 1]):
            selected = int(label[1]) - 1
        else:
            selected = None
        correct = selected == reference(view)
        valid = selected is not None
    else:
        metric = assess(view, text, scorer)
        correct, valid = metric['correct'], metric['valid_option']
    flags = diagnostics(view, style, text)
    stats.update(
        scored=1,
        correct=int(correct),
        choices=int(bool(options(view))),
        valid_choices=int(valid),
        extractable=int(value is not None),
        bare=int(value is not None and text.strip() == value),
        repetitive=int(flags['repetitive']),
        repetitive_cutoff=int(flags['repetitive'] and stats['cutoffs']),
        overlap=int(flags['instruction_overlap']),
        short_misses=int(not correct and row['tokens'] <= 2),
    )
    return stats
