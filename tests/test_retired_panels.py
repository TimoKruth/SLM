import pytest

from fastcycle import retired_panels as panels


def test_recover_groups_without_answer_keys(monkeypatch):
    monkeypatch.setattr(panels, 'body_key', lambda text: text.partition('|')[2] or None)
    previous = ({'prior'}, {'old'}, {'paragraph'})
    rows = [('a', 'new|body'), ('b', 'other|body'), ('c', 'other|paragraph'), ('d', 'OLD'), ('e', 'ok')]
    requests = ['new|body']
    groups, prompts, bodies = panels.resolve(previous, requests, rows, set(), len(rows))
    assert groups == {'prior', 'a', 'b', 'c', 'd'}
    assert prompts == {'new|body', 'old'}
    assert bodies == {'paragraph', 'body'}
    assert previous == ({'prior'}, {'old'}, {'paragraph'})
    with pytest.raises(ValueError, match='Incomplete'):
        panels.resolve(previous, requests, rows[1:], set(), 4)
    with pytest.raises(ValueError, match='Repeated'):
        panels.resolve(previous, ['other|paragraph'], rows, set(), 5)
    with pytest.raises(ValueError, match='Repeated'):
        panels.resolve(previous, ['old'], rows, set(), 5)


def test_external_stem_blocks_whole_group():
    text = 'one two three four five six seven eight nine ten eleven twelve'
    rows = [('a', 'start ' + text + ' end'), ('b', 'unrelated')]
    g, _, _ = panels.resolve((set(), set(), set()), [], rows, set(panels.grams(text)), 2)
    assert g == {'a'}
