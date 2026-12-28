"""Answer policy for the Fresh47 development sample. Never construct prompts from keys."""

import re
from collections import Counter

from benchmark_eval.tasks import extract, grade, normalized, number, prompt_for

ARMS = ('original', 'pilot', 'revised')
CHOICE_SOURCES = {
    'aqua_rat',
    'arc',
    'commonsenseqa',
    'copa',
    'cosmos_qa',
    'dream',
    'logiqa',
    'medqa',
    'openbookqa',
    'qasc',
    'quartz',
    'race',
    'social_i_qa',
    'wiqa',
}
MATH_HEADER = 'Solve this math problem and explain your calculation.'


def options(task):
    """Require consecutive labeled lines at the end and check any structured choices."""
    if task['source'] not in CHOICE_SOURCES:
        return ()
    lines = []
    for line in reversed(task['prompt'].rstrip().splitlines()):
        match = re.fullmatch(r'([A-Z])[.)]\s*(\S.*)', line)
        if not match:
            break
        lines.append(match.groups())
    lines.reverse()
    if len(lines) < 2 or any(letter != chr(65 + i) for i, (letter, _) in enumerate(lines)):
        raise ValueError('Missing or unordered option labels')
    choices = tuple(normalized(text) for _, text in lines)
    supplied = task['legacy'].get('choices')
    if (
        len(set(choices)) != len(choices)
        or supplied is not None
        and tuple(map(normalized, supplied)) != choices
    ):
        raise ValueError('Ambiguous or inconsistent option list')
    return choices


def option_index(value, choices):
    """Resolve one whole option only. Reject conflicts, duplicate interpretations and prose."""
    matches = {i for i, choice in enumerate(choices) if normalized(value) == choice}
    label = re.fullmatch(r'([A-Z])(?:[.)]\s*(.*))?', value)
    if label:
        index = ord(label[1]) - 65
        if index >= len(choices) or label[2] and normalized(label[2]) != choices[index]:
            return None
        matches.add(index)
    return next(iter(matches)) if len(matches) == 1 else None


def render(task, arm):
    if arm == 'original':
        return task['prompt']
    if arm == 'pilot':
        return prompt_for(task)
    if arm != 'revised':
        raise ValueError('Unknown prompt arm')
    prompt = task['prompt']
    if prompt.startswith(MATH_HEADER):
        prompt = 'Solve this math problem.' + prompt[len(MATH_HEADER) :]
    if options(task):
        instruction = 'Give only the exact option text.'
    else:
        instruction = {
            'math': 'Give only the final expression.',
            'gsm8k': 'Give only the final number.',
            'go_emotions': 'Give only the labels separated by semicolons.',
            'quarel': 'Give only A or B.',
        }.get(task['source'], 'Give only the short answer.')
    return prompt + '\n\n' + instruction


def reference(task):
    source = task['source']
    key = task['reference']
    choices = options(task)
    if choices:
        if source in {'aqua_rat', 'qasc'}:
            key = key.rsplit('Answer:', 1)[-1].strip()
        index = option_index(key, choices)
        if index is None:
            raise ValueError('Key does not identify a unique option')
        return index
    if source == 'gsm8k':
        target = number(key.rsplit('####', 1)[-1])
        if target is None:
            raise ValueError('Invalid decimal key')
        return target
    return key


def assess(task, text, scorer):
    """One grading rule for every arm. Report syntax independently of correctness."""
    if task['kind'] != 'legacy_proxy':
        raise ValueError('Expected an internally scored development task')
    key = reference(task)
    value = extract(text)
    if value is None:
        return dict(correct=False, extractable=False, marked=False, valid_option=False)
    choices = options(task)
    selected = option_index(value, choices) if choices else None
    if choices:
        correct = selected == key
    elif task['source'] == 'gsm8k':
        correct = number(value) == key
    elif task['source'] == 'math':
        # The legacy adapter wraps bare math in a box. An unmatched closing
        # brace must never turn a prefix of a longer response into a match.
        depth = 0
        for char in value:
            depth += (char == '{') - (char == '}')
            if depth < 0:
                break
        correct = depth == 0 and '\\boxed{' not in value and grade(task, text, scorer)['correct']
    else:
        # Keep the canonical alias policy and exact, source-specific text normalization.
        correct = grade(task, text, scorer)['correct']
        if correct is None:
            raise ValueError('Invalid internal reference')
    return dict(
        correct=correct,
        extractable=True,
        marked=bool(re.search(r'(?im)^[ \t]*Final answer:', text)),
        valid_option=selected is not None,
    )


def phrases(text, n):
    words = re.findall(r'\w+', text.casefold())
    return Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))


def diagnostics(task, arm, text):
    # Three words also detect short instructions in the revised arm.
    added = phrases(render(task, arm), 3).keys() - phrases(task['prompt'], 3).keys()
    return dict(
        instruction_overlap=bool(added.intersection(phrases(text, 3))),
        repetitive=max(phrases(text, 6).values(), default=0) >= 5,
    )
