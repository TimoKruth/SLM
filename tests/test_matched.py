import json
from types import SimpleNamespace

import pytest

from benchmark_eval.storage import sha, write
from fastcycle import matched_panel as panel
from fastcycle import matched_worker as worker
from fastcycle import study_matched as study

QUESTION = panel.source.question(
    dict(question='Which number is double two?', choices=['one', 'two', 'three', 'four'])
)


def test_generation_grading():
    def grade(text, cutoff=False):
        return study.generated_choice(QUESTION, dict(cutoff=cutoff, text=text))

    assert grade('Four  ') == 3 and grade(' B') == 1
    assert grade('four', True) is None
    assert grade('My answer is D') is None
    assert grade('') is None
    assert study.generated_choice(QUESTION.replace('A. one', 'A. B'), dict(text='B', cutoff=False)) is None


def test_unequal_subject_counts_and_missing_answers():
    result = study.summarize(
        ['first', 'first', 'second'], [1, 2, 3], {'98m': [1, 1, None], '197m': [1, 0, 3]}
    )
    assert result['paired']['candidate_only'] == 1
    assert result['paired']['both_missed'] == 1
    assert result['paired']['baseline'] == 1 and result['paired']['candidate'] == 2
    assert result['macro_percent'] == {'98m': 25.0, '197m': 75.0}
    assert result['invalid'] == {'98m': 1, '197m': 0}


def test_incomplete_or_changed_journals_never_unlock(tmp_path):
    write(tmp_path / 'requests.json', [QUESTION])
    write(tmp_path / '98m.json', [])
    digests = {'98m': sha(tmp_path / '98m.json')}
    coverage = dict(draw=dict(tasks=1))
    write(tmp_path / 'locked.json', dict(journals=digests))
    with pytest.raises(ValueError, match='Incomplete benchmark'):
        study.score(tmp_path, coverage, lambda: pytest.fail('early unlock'))
    digests['197m'] = 'unavailable'
    write(tmp_path / 'locked.json', dict(journals=digests))
    with pytest.raises(ValueError, match='Missing answers'):
        study.score(tmp_path, coverage, lambda: pytest.fail('early unlock'))
    write(tmp_path / '98m.json', [{}])
    with pytest.raises(ValueError, match='Changed journal'):
        study.score(tmp_path, coverage, lambda: pytest.fail('early unlock'))


def test_paired_journal_order_and_tail(monkeypatch, tmp_path):
    tok = SimpleNamespace(token_to_id=lambda t: 0, decode=lambda x: str(x[0]))
    monkeypatch.setattr(panel, 'encode', lambda t, p: [([int(p)], [1, 2])] * 4)
    monkeypatch.setattr(worker, 'decode', lambda m, ids, *args: ids)
    monkeypatch.setattr(worker, 'score_batch', lambda m, pairs: [-1.0] * 4)
    journal = tmp_path / 'journal'
    progress = []
    names = list('1234567')
    rows = worker.predict(None, tok, names, lambda: None, progress.append, journal)
    assert [r['text'] for r in rows] == names
    assert [json.loads(line) for line in journal.read_text().splitlines()] == rows
    assert progress == [4, 7]


def test_fresh_subjects_and_encoding():
    assert not set(panel.SUBJECTS).intersection(panel.source.SUBJECTS + panel.support_panel.SUBJECTS)
    tok = SimpleNamespace(encode=lambda t: SimpleNamespace(ids=list(t.encode())))
    pairs = panel.encode(tok, QUESTION)
    assert len(pairs) == 4 and bytes(pairs[3][1]) == b'four<eos>'
    assert panel.encode(tok, QUESTION + '<eos>') is None
    assert panel.encode(tok, QUESTION.replace('number', 'x' * 990)) is None


def test_third_panel_fails_closed_before_reading_any_question(monkeypatch, tmp_path):
    from fastcycle import retired_matched

    path = tmp_path / 'requests.json'
    write(path, [])
    monkeypatch.setattr(retired_matched, 'REQUESTS', path)
    monkeypatch.setattr(retired_matched, 'read', lambda path: pytest.fail('opened unverified questions'))
    with pytest.raises(ValueError, match='Changed matched request'):
        retired_matched.exclusions()
