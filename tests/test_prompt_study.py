import hashlib
import json

import pytest

from benchmark_eval.tasks import legacy_scorer, prompt_for
from prompt_study.policy import ARMS, assess, diagnostics, options, reference, render
from prompt_study.study import journal, pairs, suite, summarize


def task(source='arc', prompt='Choose.\nA. East\nB. West', key='West', **metadata):
    return dict(
        source=source,
        id='test',
        kind='legacy_proxy',
        prompt=prompt,
        reference=key,
        legacy=dict(source=source, answer=key, prompt=prompt, **metadata),
    )


@pytest.fixture(scope='module')
def scorer():
    return legacy_scorer()


@pytest.mark.parametrize('answer', ['West', 'B', 'B. West', 'B)West', 'Explanation.\nFinal answer: B'])
def test_exact_choice_forms(scorer, answer):
    assert assess(task(), answer, scorer)['correct']


@pytest.mark.parametrize(
    'answer',
    [
        'A. West',
        'B. East',
        'C',
        'maybe B',
        'West or East',
        'B\nWest',
        'Final answer: A\nFinal answer: B',
        'Final answer: B\nMore',
    ],
)
def test_no_partial_or_conflicting_answer(scorer, answer):
    assert not assess(task(), answer, scorer)['correct']


def test_options_require_alignment():
    for t in (
        task(choices=['West', 'East']),
        task(prompt='A. West\nB. WEST'),
        task(prompt='A. West\nC. East'),
        task(key='South'),
    ):
        with pytest.raises(ValueError):
            reference(t)


def test_native_option_keys_and_prompt_blindness(scorer):
    for t in (
        task('qasc', key='Reason\nAnswer: West'),
        task('aqua_rat', 'Pick\nA)East\nB)West', 'Answer: B)West'),
    ):
        assert options(t) == ('east', 'west')
        assert assess(t, 'B. West', scorer)['correct']
        assert assess(t, 'West', scorer)['correct']
        assert render(t, 'original') == t['prompt']
        assert render(t, 'pilot') == prompt_for(t)
        assert 'option text' in render(t, 'revised')
        for arm in ARMS:
            other = dict(t, reference='East', legacy=dict(t['legacy'], answer='East'))
            assert render(t, arm) == render(other, arm)


def test_math_aliases_and_external_grades(scorer):
    gsm = task('gsm8k', key='Steps\n#### 7')
    assert assess(gsm, '7.00', scorer)['correct']
    for answer in ('7,', '7 kg', 'approximately 7', '7.001', 'NaN'):
        assert not assess(gsm, answer, scorer)['correct']
    math = task('math', key=r'\boxed{7}')
    assert assess(math, '7', scorer)['correct']
    assert not assess(math, '7} trailing', scorer)['correct']
    assert not assess(task('triviaqa', aliases=['W']), 'W', scorer)['correct']
    with pytest.raises(ValueError):
        assess(dict(task(), kind='external'), 'B', scorer)


def test_design_rotates_and_pins_grader():
    tasks = [dict(task(), id=str(i)) for i in range(3)]
    order = [arm for _, arm in pairs(tasks)]
    assert order[::3] == list(ARMS)
    prepared = suite(tasks)
    assert len(prepared['policy_sha256']) == 64
    assert len({q['id'] for q in prepared['general']}) == 9
    for q, (t, arm) in zip(prepared['general'], pairs(tasks), strict=True):
        assert prompt_for(q) == render(t, arm)
        assert 'reference' not in q
    assert diagnostics(task(), 'revised', 'Give only the exact option text.')['instruction_overlap']
    assert not diagnostics(task(), 'original', 'Give only the exact option text.')['instruction_overlap']


def test_matched_totals_reject_drift_and_partial_answers():
    tasks = [task()]
    rows = [
        dict(
            source=t['source'],
            id=arm + '/' + t['id'],
            text=answer,
            stop_reason='eos',
            allocation={'effective_output_tokens': 256},
            actual_prompt_tokens=100,
            generated_tokens=1,
        )
        for (t, arm), answer in zip(pairs(tasks), ('A', 'Final answer: B', 'West'), strict=True)
    ]
    result = summarize(tasks, rows)
    assert result['totals']['original']['correct'] == 0
    assert result['totals']['pilot']['marked'] == 1
    assert result['totals']['revised']['bare'] == 1
    assert result['paired']['original_vs_revised']['second_only'] == 1
    for changed in [rows[:-1], rows[::-1], [dict(rows[0], generated_tokens=257), *rows[1:]]]:
        with pytest.raises(ValueError):
            summarize(tasks, changed)


def test_journal_digest(tmp_path):
    payload = json.dumps({'id': 'demo'}).encode()
    file = tmp_path / 'responses.jsonl'
    file.write_bytes(payload)
    evidence = {'journal_sha256': hashlib.sha256(payload).hexdigest()}
    assert journal(tmp_path, evidence) == [{'id': 'demo'}]
    file.write_bytes(payload + b'\n')
    with pytest.raises(ValueError):
        journal(tmp_path, evidence)


def test_training_target_filter_is_conservative():
    from tools.inspect_math_targets import target

    assert target(task('math', key=r'proof \boxed{9}')) == '9'
    assert target(task('math', key=r'\boxed{1} or \boxed{2}')) is None
    assert target(task('math', key=r'\boxed{\frac{1}{3}}')) is None
    assert target(task('gsm8k', key='#### 3.25')) == '3.25'
    assert target(task('gsm8k', key='#### 3 km')) is None
    assert target(task('aqua_rat', 'Choose\nA)Blue\nB)Red', 'Answer: B)Red')) == 'Red'
    assert target(task('aqua_rat', 'Choose\nA)Blue\nB)Red', 'Answer: B)Blue')) is None
    assert target(task('tabmwp', key='4 kg')) == '4 kg'
    assert target(task('tabmwp', key='4\n5')) is None
