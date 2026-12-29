"""Reader checks use only tiny synthetic examples on CPU."""

import math

import numpy as np
import pytest

from fastcycle.span_data import Passage, parse
from fastcycle.span_model import Reader, best_span, loss_fn
from fastcycle.study_reader import rate


def test_offsets_round_trip_and_repeated_unicode():
    item = Passage(
        ' tea 日本 tea', list(range(10)), [(0, 4), (4, 5), (5, 6), (5, 6), (6, 7), (6, 7), (7, 11)]
    )
    assert item.labels('tea') == [(3, 3), (9, 9)]
    assert item.labels('日本') == [(5, 8)]
    assert not item.labels('ea')
    with pytest.raises(ValueError):
        item.answer(2, 4)


def test_no_alternatives_and_no_missing_body():
    q = 'Read.\n\nPassage: Water.\n\nQuestion: Which?'
    assert parse(q) == ('Which?', 'Water.')
    assert parse(q + '\nA. Tea\nB. Coffee') is None
    assert parse('Question: which?') is None


def test_valid_best_span():
    item = Passage('abc', list(range(5)), [(0, 1), (1, 2), (2, 3)])
    z = np.array([[100, 100, 2, 3, 7], [200, 100, 7, 9, 1]], dtype=float)
    assert best_span(item, z) == (3, 3)
    z[1, 4] = np.nan
    with pytest.raises(ValueError):
        best_span(item, z)


def test_marginal_does_not_mix_boundaries():
    import mlx.core as mx

    def fake(x, f):
        return mx.zeros((1, 2, 3))

    assert loss_fn(fake, mx.array([[1, 2, 3]]), mx.array([[0, 0, 0, 2, 2, -1, -1]])).item() == pytest.approx(
        math.log(9 / 2)
    )


@pytest.mark.parametrize('depth', [0, 1, 2])
def test_masks_and_gradients(depth):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from slm.model import ModelConfig

    model = Reader(ModelConfig(vocab_size=16, dim=16, layers=2, heads=2, hidden=24), depth)
    x = mx.array([[1, 2, 3, 4, 0], [1, 2, 3, 4, 5]])
    first = mx.array([2, 3])
    scores = np.asarray(model(x, first))
    assert np.all(scores[0, :, [0, 1, 4]] < -1e8)
    np.testing.assert_allclose(scores[0, :, :4], np.asarray(model(x[:1, :4], first[:1]))[0], atol=2e-5)
    loss, grad = nn.value_and_grad(model, loss_fn)(model, x, mx.array([[2, 2, 3, -1, -1], [3, 3, 3, 4, 4]]))
    assert math.isfinite(loss.item())
    assert all(np.isfinite(np.asarray(v)).all() for _, v in tree_flatten(grad))
    assert rate(300) > rate(1) > 0 and rate(9000) == pytest.approx(3e-6)
