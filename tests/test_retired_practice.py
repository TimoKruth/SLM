import hashlib
import json

import pytest

from fastcycle import retired_practice as spent


def test_practice_filter_blocks_whole_groups_and_late_siblings():
    index = spent.Exclusions(
        [('taken', ['Who painted this mural?', 'Name its painter.']), ('second', ['Short form'])]
    )
    rows = [
        ('a', 'Harmless first record'),
        ('b', 'unrelated'),
        ('a', 'WHO painted THIS mural!'),
        ('d', 'B. name its painter. Other words.'),
        ('taken', 'New text'),
    ]
    assert (
        index.blocked_groups(iter(rows))
        == index.blocked_groups(reversed(rows))
        == {'a', 'd', 'taken', 'second'}
    )
    assert index.groups == {'taken', 'second'}
    assert index.variants == 3
    with pytest.raises(ValueError):
        index.blocked_groups([('', 'A question')])


def test_matching_is_contiguous_and_respects_word_boundaries():
    index = spent.Exclusions(
        [('a', ['Straße 18', 'Straße 18', 'Straße 18 north']), ('b', ['Straße 19 north', 'Crème brûlée'])]
    )
    assert index.variants == 4
    for positive in ('STRASSE １８', 'A. STRASSE 19 - NORTH?', 'Cre\u0300me\tbrûlée', 'Text\nstraße 18.'):
        assert index.matches(positive)
    for negative in ('xStraße 18', 'Straße 180', 'Straße 19', 'Straße red 18', 'crème'):
        assert not index.matches(negative)


@pytest.mark.parametrize(
    'bad', [[], [('a', [])], [('a', 'foo')], [('a', ['?!'])], [('a', ['text']), ('a', ['other'])]]
)
def test_missing_or_duplicate_cohort(bad):
    with pytest.raises(ValueError):
        spent.Exclusions(bad)


def test_only_question_fields_required_and_digest_precedes_parse(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    name = 'acquisition-demo/facts.json'
    p = root / 'runs' / name
    p.parent.mkdir(parents=True)
    records = [
        dict(group=str(i), kind='author', questions=[f'Who wrote the book number {i}?', 'q2', 'q3'])
        for i in range(192)
    ]
    raw = json.dumps(records).encode()
    p.write_bytes(raw)
    monkeypatch.setattr(spent, 'COHORTS', {name: hashlib.sha256(raw).hexdigest()})
    index = spent.Exclusions(spent._read(root))
    assert index.matches('Who directed the book number 18?')
    assert index.matches('Question: who wrote the book number 175?')
    p.write_text('broken')
    with pytest.raises(ValueError, match='changed'):
        list(spent._read(root))
    p.unlink()
    real = root / 'real'
    real.write_bytes(raw)
    p.symlink_to(real)
    with pytest.raises(ValueError, match='regular'):
        list(spent._read(root))
