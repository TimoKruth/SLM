"""Small CPU exercises for paired evidence selection. No model or corpus download."""

from types import SimpleNamespace

import numpy as np
import pytest

from fastcycle.grounding_data import candidates, eligible
from fastcycle.grounding_worker import loss_fn, objective, reduction


def test_margin_ignores_fixed_answer_preference():
    import mlx.core as mx

    # AB and BA shift by the same amount when a model always favors A.
    values = mx.array([1.0, 2.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    shift = mx.array([-0.5, 0.5, 0.5, -0.5, 0.0, 0.0, 0.0, 0.0])
    assert objective(values, 0.25).item() == pytest.approx(objective(values + shift, 0.25).item())
    grad = mx.grad(lambda x: objective(x, 0.0))(values)
    assert grad.tolist() == pytest.approx([1 / 6, 1 / 6, 0, 0, 1 / 6, 1 / 6, 1 / 6, 1 / 6])
    grad = mx.grad(lambda x: objective(x, 0.25))(values)
    assert grad[0].item() > 1 / 6 and grad[2].item() < 0


def test_sparse_loss_matches_independent_sequence_losses(saved_model):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    _, _, model = saved_model
    ids = np.array(
        [[1, 3, 7, 4, 8, 2, 0], [1, 3, 6, 4, 7, 5, 2], [1, 3, 7, 4, 7, 5, 2], [1, 3, 6, 4, 8, 2, 0]] * 2,
        dtype=np.int32,
    )
    mask = np.zeros_like(ids)
    mask[:, 4:] = ids[:, 4:] != 0
    idx, labels, reducer = reduction(ids, mask)
    np.testing.assert_allclose(reducer.sum(axis=1), 1)
    args = list(map(mx.array, [ids[:, :-1], idx, labels, reducer]))

    def dense(m):
        nll = nn.losses.cross_entropy(m(args[0]), mx.array(ids[:, 1:]), reduction='none')
        active = mx.array(mask[:, 1:])
        losses = mx.sum(active * nll, axis=1) / active.sum(axis=1)
        return objective(losses, 0.25)

    value, grad = nn.value_and_grad(model, loss_fn)(model, *args, mx.array(0.25))
    expected, reference = nn.value_and_grad(model, dense)(model)
    assert value.item() == pytest.approx(expected.item(), abs=1e-5)
    for (name, a), (other, b) in zip(tree_flatten(grad), tree_flatten(reference), strict=True):
        assert name == other
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=2e-5)


def test_select_distinct_evidence():
    tok = SimpleNamespace(encode=lambda text: SimpleNamespace(ids=text.split()))

    def row(i, q, a):
        return dict(
            original_id=i, prompt='Use the passage.\n\nPassage: One two three.\nQuestion: ' + q, answer=a
        )

    a, b = row(1, 'First?', 'One'), row(2, 'Second?', 'two')
    assert eligible(a) == eligible(b)
    assert not eligible(row(3, 'Third?', 'absent'))
    assert list(candidates([a, b], tok, 128)) == [(a, b)]
    assert not list(candidates([a, row(4, 'Other?', 'One two')], tok, 128))
    assert not list(candidates([a, b, row(5, 'First?', 'three')], tok, 128))
