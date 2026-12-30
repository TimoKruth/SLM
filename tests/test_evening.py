"""Small public tests of weight averaging, ordering and evaluation exclusions."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from fastcycle import choice_order as choice
from fastcycle import study_merge as merge
from fastcycle.evening_panel import draw


def test_each_slot_is_equally_frequent():
    for n in range(2, 9):
        orders = choice.permutations(n)
        assert len(set(orders)) == len(orders)
        assert orders[:2] == [tuple(range(n)), tuple(reversed(range(n)))]
        for col in zip(*orders, strict=True):
            assert Counter(col) == dict.fromkeys(range(n), len(orders) // n)


def test_calibration_keeps_input_coordinates_and_checks_missing_order():
    import mlx.core as mx

    class Encoder:
        def encode(self, text):
            return SimpleNamespace(ids=[5 + len(text), 2])

    class Network:
        def rank(self, ids, ends):
            return mx.take_along_axis(ids, mx.maximum(ends - 1, 0), axis=1).astype(mx.float32)

    prompts = ['Choose one.\n\nWhat?\nA. first\nB. second\nC. x\nD. zzz']
    scores = choice.rank(Network(), Encoder(), prompts, 'calibrated', lambda: None, lambda *_: None)
    result = choice.analyze(prompts, scores)
    assert result == {'dual': (['second'], 2), 'balanced': (['second'], 8), 'calibrated': (['second'], 10)}
    scores[0, 8:10, 1] = 1000
    assert choice.analyze(prompts, scores)['calibrated'] == (['first'], 10)
    scores[0, 5, 0] = np.nan
    with pytest.raises(ValueError, match='Incomplete'):
        choice.analyze(prompts, scores)


def test_label_prior_stays_fixed():
    p = choice.parse_options('Please answer yes or no.\n\nIs it Monday?')
    assert choice.counts(p) == dict.fromkeys(choice.POLICIES, 2)
    assert choice.select(p, np.array([[1, 0], [0, 2]]), 'calibrated')[0] == 1


def test_mean_preserves_frozen_prefix(tmp_path):
    import mlx.core as mx

    def write(name, x):
        path = tmp_path / (name + '.safetensors')
        mx.save_safetensors(
            str(path), {'backbone.embedding.weight': mx.array([x]), 'option.weight': mx.array([x, x])}
        )
        return path

    values = dict(merge.mean_tensors([write('a', 1.0), write('b', 3.0)], write('base', 0.0)))
    assert values['backbone.embedding.weight'].tolist() == [0.0]
    assert values['option.weight'].tolist() == [2.0, 2.0]


def test_gate_and_tie_break_are_order_invariant():
    def row(correct, option, views):
        return dict(
            correct=correct,
            evaluations=views,
            by_route=dict(option=dict(correct=option), span=dict(correct=50), causal=dict(limited=1)),
        )

    data = {
        'shared-dual': row(434, 363, 2),
        'raw-balanced': row(437, 365, 8),
        'all-dual': row(437, 365, 2),
        'shared-calibrated': row(445, 360, 10),
    }
    assert merge.choose(data) == dict(qualified=True, policy='all-dual')
    assert merge.choose(dict(reversed(list(data.items())))) == merge.choose(data)
    assert merge.choose({'shared-dual': data['shared-dual']}) == dict(qualified=False, policy='raw-dual')


def test_panel_respects_held_groups_prompts_passages_and_quota():
    def sample(g, p):
        return dict(group=g, prompt=p, source='x')

    pool = {
        'x': [
            sample('seen', 'other'),
            sample('z', 'TEXT'),
            sample('a', 'ok'),
            sample('a', 'duplicate'),
            sample('b', 'Read.\n\nPassage: Hidden\n\nQuestion: Why?'),
        ]
    }
    rows, info = draw(pool, {'seen'}, {'text'}, {'hidden'}, 42, lambda r: True, 3)
    assert [r['group'] for r in rows] == ['a']
    assert info['shortfall'] == {'x': 2}


def test_both_journals_are_required_before_opening_panel(tmp_path, monkeypatch):
    from fastcycle import study_evening as study

    monkeypatch.setattr(study, 'policies', lambda: {'control': 'shared-dual', 'candidate': 'raw-dual'})
    monkeypatch.setattr(study, 'partition', lambda *_: ([0], [1], ['choose'], ['free']))
    with pytest.raises(ValueError, match='Incomplete passes'):
        study.check_journals(tmp_path, ['choose', 'free'], None, {'control': {}})
