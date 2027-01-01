from collections import Counter

import numpy as np
import pytest

from fastcycle import clues_data as data
from fastcycle import study_clues as study


def test_partner_never_consults_the_reserved_question():
    anchor = 'What island has a castle?'
    assert data.partner([anchor, 'Which castle?', 'Where are medieval island towers?']) == 2
    assert data.partner([anchor, 'Which castle?', anchor]) == 1
    with pytest.raises(ValueError):
        data.partner([anchor] * 4)


def test_controlled_exposures():
    rows = [dict(prompts=['island', 'island', 'country castle'])] * data.SIZE
    schedules = {k: np.array(list(data.schedule(rows, k, data.SEEDS[0]))) for k in data.KINDS}
    for kind, slots in schedules.items():
        assert slots.shape == (512, 8)
        assert np.array_equal(slots // 3, schedules['repeat'] // 3)
        assert Counter((slots // 3).ravel()) == dict.fromkeys(range(128), 32)
        assert (slots % 3 == 0).sum() == (4096 if kind == 'repeat' else 2048)
    np.testing.assert_array_equal(schedules['curate'], schedules['balance'])
    assert set((schedules['curate'] % 3).ravel()) == {0, 2}


def test_only_answer_and_eos_contribute():
    ids = np.arange(12).reshape(2, 6)
    mask = np.array([[0, 0, 1, 1, 0, 0], [0, 0, 1, 1, 1, 0]])
    for balanced in (True, False):
        pos, y, w = data.targets(ids, mask, balanced)
        assert list(pos[:5]) == [1, 2, 6, 7, 8]
        assert list(y[:5]) == [2, 3, 8, 9, 10]
        np.testing.assert_allclose(w[:5], [0.5, 0.5, 0.4, 0.2, 0.4] if balanced else [1] * 5)
        assert not w[5:].any()


def test_filters_do_not_match_substrings():
    def row(q, a):
        return dict(prompt=data.FACT_HEADER + q, answer=a, source='triviaqa', split='train')

    class Tokenizer:
        def encode(self, text):
            return type('Encoding', (), {'ids': [0]})

    assert data.eligible(Tokenizer(), row('Where is New—York?', 'NEW YORK')) == 'copy'
    assert data.eligible(Tokenizer(), row('Where is Yorkshire?', 'York')) != 'copy'


def test_paired_bootstrap_uses_answers_once():
    result = study.compare([[0, 0]] * 3, [[1, 0]] * 3)
    assert result == dict(questions=2, net_by_seed=[1, 1, 1], delta_pp=50.0, interval_pp=[0, 100])


def test_reject_incomplete_journals_and_length_stops(monkeypatch):
    monkeypatch.setattr(data, 'SIZE', 2)
    counts = dict.fromkeys(study.PANELS, 2)
    labels = ['one', 'two'] * 2 + ['three', 'four'] * 2
    journals = {name: [dict(text=a.upper(), tokens=1) for a in labels] for name in ['parent', *study.ARMS]}
    journals['balance-1'][2]['tokens'] = 16
    outcome = study.summarize(journals, labels, counts)
    assert outcome['scores']['balance-1']['reserved']['correct'] == 1
    assert outcome['contrasts']['balance-repeat']['net_by_seed'] == [-1, 0, 0]
    assert not outcome['advance']
    journals['vary-2'].pop()
    with pytest.raises(ValueError, match='Truncated'):
        study.summarize(journals, labels, counts)


def test_retirement_keeps_whole_groups_and_underlying_questions():
    from fastcycle.retired_clues import extend
    from fastcycle.retired_practice import Exclusions

    entries = [
        ('g', data.FACT_HEADER + 'Who wrote this book?'),
        ('h', 'Read.\n\nPassage: Original text.\nQuestion: Which text?'),
    ]
    previous = ({'prior'}, set(), set())
    (groups, _, bodies), practice = extend(previous, entries, 2)
    assert groups == {'prior', 'g', 'h'} and previous[0] == {'prior'}
    assert 'original text.' in bodies
    assert Exclusions(practice).blocked_groups([('sibling', 'New header. Who wrote this book?')]) == {
        'sibling',
        'g',
    }
    with pytest.raises(ValueError):
        extend(previous, entries * 2, 4)


def test_replay_prevents_scoring_a_practiced_partner(monkeypatch):
    from tools.clues_report import validate_cohort

    monkeypatch.setattr(data, 'SIZE', 1)
    rows = [dict(prompts=['island', 'tower', 'island castle'], answer='x')]
    coverage = dict(counts=dict.fromkeys(study.PANELS, 1), changed_partners=0, retired=6)
    retired = list(enumerate(['island', 'tower', 'island castle', 'other', 'dev', 'science']))
    labels = ['x', 'x', 'y', 'z']
    questions = ['island', 'other', 'dev', 'science']
    validate_cohort(rows, questions, labels, retired, coverage)
    questions[1] = 'tower'
    with pytest.raises(ValueError, match='Candidate drift'):
        validate_cohort(rows, questions, labels, retired, coverage)
