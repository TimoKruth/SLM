import hashlib
import json

import pytest

from tools.diagnose_reference_pilot import (
    development,
    echoes,
    equivalent_form,
    journal,
    repeats,
    without_leading_instruction,
)


def task(prompt='Choose.\nA. North\nB. South', source='arc', reference='South', **kwargs):
    return dict(prompt=prompt, source=source, kind='legacy_proxy', reference=reference, legacy=kwargs)


def test_literal_copy_detection_excludes_the_original_question():
    prefix = 'You may explain your reasoning. '
    assert echoes(task(), prefix + 'South')
    assert not echoes(task(prompt=prefix + 'Now answer.'), prefix)
    assert without_leading_instruction(task(), prefix + 'South') == 'South'
    assert without_leading_instruction(task(), 'North. ' + prefix + 'South') == 'North. ' + prefix + 'South'
    assert repeats('one two three four five six ' * 5)
    assert not repeats('one two three four five six ' * 4)


def test_choice_review_requires_an_unambiguous_complete_option():
    assert equivalent_form(task(), 'Final answer: B') == 'letter_only'
    assert equivalent_form(task(), 'B. South') == 'letter_and_text'
    assert (
        equivalent_form(task(source='qasc', reference='Explanation\nAnswer: South'), 'B. South')
        == 'letter_and_text'
    )
    for text in [
        'C',
        'B. North',
        'A. South',
        'B or A',
        'Probably B',
        'B\nSouth',
        'Final answer: B\nFinal answer: A',
    ]:
        assert equivalent_form(task(), text) is None
    for prompt in ['A. North\nC. South', 'A. South\nB. South', 'A. North\nB. South\nOther prose']:
        assert equivalent_form(task(prompt=prompt), 'B') is None


def test_numeric_and_alias_review_never_searches_inside_answers():
    math = task(source='gsm8k', reference='Work\n#### 7')
    assert equivalent_form(math, '7.00') == 'equal_decimal'
    assert equivalent_form(math, '7 units') is None
    assert equivalent_form(math, '7.01') is None
    trivia = task(source='triviaqa', aliases=['Southward'])
    assert equivalent_form(trivia, 'southward') == 'listed_alias'
    assert equivalent_form(trivia, 'southward bound') is None


def test_journal_requires_exact_content_length_and_order(tmp_path):
    path = tmp_path / 'journal'
    records = [dict(source='arc', id=str(i)) for i in range(2)]
    path.write_text(''.join(json.dumps(r) + '\n' for r in records))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert journal(path, digest, records) == records
    with pytest.raises(ValueError, match='order'):
        journal(path, digest, records[::-1])
    with pytest.raises(ValueError, match='Incomplete'):
        journal(path, digest, records[:1])
    path.write_text('')
    with pytest.raises(ValueError, match='digest'):
        journal(path, digest, records)


def test_development_rejects_grade_drift_and_excludes_external():
    row = dict(
        expected='South', token_budget=256, generated='North', correct=False, stop_reason='special_token'
    )
    external = dict(task(source='apps'), kind='external')

    def score(legacy, text):
        return {'correct': text == 'South'}

    totals = development([task(), external], [row, dict(row, correct=None)], score)
    assert set(totals) == {'arc'}
    assert totals['arc']['scored'] == 1 and totals['arc']['correct'] == 0
    with pytest.raises(ValueError, match='grade'):
        development([task()], [dict(row, correct=True)], score)
