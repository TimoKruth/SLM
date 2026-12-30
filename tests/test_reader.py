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


def test_reader_route_never_overrides_boolean_or_choices():
    from fastcycle.reader_inference import route

    for header in ['Answer yes or no using the passage.', 'Choose the more plausible cause.']:
        assert route(None, header + '\n\nPassage: Water.\n\nQuestion: Which?') is None
    assert (
        route(None, 'Answer the question using the passage.\n\nPassage: Water.\n\nQuestion: Why?\nA. a\nB. b')
        is None
    )


def test_span_validation_rejects_replaced_text(tmp_path, monkeypatch):
    import json

    from benchmark_eval.storage import sha
    from fastcycle import study_reader_eval as study

    item = Passage('alpha beta', [1, 3, 7, 8], [(0, 5), (5, 10)])
    monkeypatch.setattr(study, 'route', lambda tok, p: item)
    path = tmp_path / 'arm.jsonl'

    def read_prediction(value):
        row = dict(index=0, start=3, end=3, generated=value, seconds=0.1)
        path.write_text(json.dumps(row) + '\n')
        return study.validated(tmp_path, 'arm', ['prompt'], dict(sha256=sha(path), count=1), None)

    with pytest.raises(ValueError, match='Invalid extracted'):
        read_prediction('alpha')


def test_transposed_boundaries_are_not_interleaved():
    import mlx.core as mx

    from fastcycle.reader_inference import predict

    item = Passage('abc', [1, 4, 7, 8, 9], [(0, 1), (1, 2), (2, 3)])

    def model(ids, first):
        return mx.array([[[-1e9, -1e9], [-1e9, -1e9], [-8.0, -6.0], [3.0, -4.0], [-9.0, 5.0]]]).transpose(
            0, 2, 1
        )

    assert predict(model, item) == dict(start=3, end=4, generated='bc')


def test_marginal_loss_matches_joint_numpy_probability():
    import mlx.core as mx

    raw = np.array(
        [[[1.0, -2.0], [0.2, 0.3], [0.5, -1.0]], [[0.8, -1.0], [-3.0, 0.0], [1.0, 4.0]]], dtype=np.float32
    )

    def model(ids, first):
        return mx.array(raw).transpose(0, 2, 1)

    probs = np.exp(raw) / np.exp(raw).sum(axis=1, keepdims=True)
    correct = [
        probs[0, 0, 0] * probs[0, 1, 1] + probs[0, 2, 0] * probs[0, 2, 1],
        probs[1, 1, 0] * probs[1, 2, 1],
    ]
    ids = mx.array([[1, 2, 3], [2, 3, 4]])
    labels = mx.array([[0, 0, 1, 2, 2], [0, 1, 2, -1, -1]])
    assert loss_fn(model, ids, labels).item() == pytest.approx(-np.log(correct).mean(), abs=1e-5)
