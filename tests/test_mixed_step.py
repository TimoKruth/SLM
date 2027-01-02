"""Synthetic CPU correctness only. No timing or checkpoint inference."""

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pytest
from mlx.utils import tree_flatten

from fastcycle.joint_model import JointModel
from fastcycle.mixed_step import make_mixed_step, mixed_objective
from fastcycle.switch_worker import objective
from fastcycle.tandem_worker import causal
from slm.model import ModelConfig


def tiny():
    mx.random.seed(11)
    model = JointModel(ModelConfig(vocab_size=64, dim=32, layers=2, heads=2, hidden=64, context=16), 1)
    opt = optim.AdamW(learning_rate=1e-4, bias_correction=True)
    opt.init(model.trainable_parameters())
    return model, opt


def batch(kind):
    x = mx.array(np.arange(32, dtype=np.int32).reshape(4, 8) + 1)
    if kind == 'language':
        return causal, (x, x + 1, mx.ones(x.shape))
    if kind == 'choice':
        return objective, (x, mx.array([[i // 2, 1, 3, 5, 7, -1, -1, -1, -1] for i in range(4)]))
    return objective, (x, mx.array([[i, 1, 3, 5, 7] for i in range(4)]))


@pytest.mark.parametrize('kind', ['language', 'choice', 'matching'])
def test_synthetic_master_gradients(kind):
    model, _ = tiny()
    fn, args = batch(kind)
    baseline, exact = nn.value_and_grad(model, fn)(model, *args)
    result, approx = nn.value_and_grad(model, mixed_objective(fn))(model, *args)
    assert result.dtype == mx.float32
    assert result.item() == pytest.approx(baseline.item(), abs=0.03)
    assert all(t.dtype == mx.float32 for _, t in tree_flatten(approx))
    a, b = [np.concatenate([np.array(t).ravel() for _, t in tree_flatten(tree)]) for tree in (exact, approx)]
    assert np.linalg.norm(b - a) < 0.06 * np.linalg.norm(a)


def test_compiled_steps_preserve_master_and_moments():
    model, opt = tiny()
    old = model.backbone.embedding.weight
    natural = make_mixed_step(model, opt, objective)
    language = make_mixed_step(model, opt, causal)
    for i, k in enumerate(('language', 'choice', 'matching', 'language'), 1):
        fn = language if k == 'language' else natural
        loss, norm = fn(mx.array(1e-4), *batch(k)[1])
        mx.eval(loss, norm, model.parameters(), opt.state)
        assert np.isfinite(loss.item()) and norm.item() > 0
        assert opt.state['step'].item() == i
        assert all(t.dtype == mx.float32 for _, t in tree_flatten(model.parameters()))
        assert all(t.dtype == mx.float32 for n, t in tree_flatten(opt.state) if n.endswith(('.m', '.v')))
    updated = model.backbone.embedding.weight
    assert not mx.array_equal(updated, old).item()
    assert not mx.array_equal(updated, updated.astype(mx.bfloat16).astype(mx.float32)).item()


def test_restore_master_on_failure_and_reject_wrong_precision():
    model, opt = tiny()
    old = model.backbone.embedding.weight

    def fail(view):
        assert view.model.backbone.embedding.weight.dtype == mx.bfloat16
        raise RuntimeError('interrupted')

    with pytest.raises(RuntimeError, match='interrupted'):
        mixed_objective(fail)(model)
    assert model.backbone.embedding.weight is old
    model.backbone.set_dtype(mx.bfloat16)
    with pytest.raises(ValueError, match='master weight'):
        make_mixed_step(model, opt, causal)
