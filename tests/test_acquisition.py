from collections import Counter

import pytest

from fastcycle import acquisition_data as data
from fastcycle import study_acquisition as study


def test_spacing_holds_whole_batches_and_multiplicity_fixed():
    for seed in data.SEEDS:
        spaced, cluster = [list(data.schedule(seed, flag)) for flag in (False, True)]
        assert data.validate(spaced, cluster) == [12, 3]
        assert Counter(spaced) == Counter(cluster)
        replacement = cluster.copy()
        replacement[1] = replacement[0]
        with pytest.raises(ValueError, match='intact'):
            data.validate(spaced, replacement)
        reordered = cluster.copy()
        frame, ids = reordered[0]
        reordered[0] = (frame, tuple(reversed(ids)))
        with pytest.raises(ValueError, match='intact'):
            data.validate(spaced, reordered)
        with pytest.raises(ValueError, match='Spacing'):
            data.validate(spaced, spaced)


def test_controlled_headers_and_held_wording():
    kind, variants = data.transform('Who wrote the midnight story?')
    assert kind == 'author'
    assert data.transform('Who wrote the midnight story? Why?') is None
    row = dict(questions=variants)
    assert len(set(data.frames(row, True))) == 8
    assert len(set(data.frames(row, False))) == 4
    assert set(data.frames(row, True)) & set(data.probes(row)) == {data.probes(row)[0]}
    assert data.TEST not in data.HEADERS


def test_crossover_uses_opposite_half_for_same_question():
    a = {'joint': [1] * 96 + [0] * 96}
    b = {'joint': [0] * 96 + [1] * 96}
    assert study.combine(a, b)['joint'] == [1] * 192
    assert study.combine(b, a)['joint'] == [0] * 192
    with pytest.raises(ValueError):
        study.combine(a, {'joint': [1] * 190})


def test_scoring_requires_correct_answers_under_all_four_forms():
    rows = [
        dict(method='causal', stop_reason='complete', generated=' A ', generated_tokens=1) for _ in range(768)
    ]
    rows[0].update(stop_reason='token_limit', generated_tokens=16)
    rows[-1]['generated'] = 'other'
    m = study.hits(rows, ['a'] * 192)
    assert list(map(sum, m.values())) == [191, 192, 192, 191, 190]
    rows[0]['method'] = 'span'
    with pytest.raises(ValueError):
        study.hits(rows, ['a'] * 192)


def test_two_seeds_with_opposite_order():
    assert len(set(study.ARMS)) == 16
    assert [s[:-1] for s in study.ARMS[:8]] == [s[:-1] for s in reversed(study.ARMS[8:])]
    assert study.spec('rewrite-cluster-b2') == (data.SEEDS[1], 'b', True, True)
    assert study.TOTAL == 6144
    assert study.rate(24) == pytest.approx(0.0003)
    assert study.rate(data.STEPS) == pytest.approx(0.00003)
