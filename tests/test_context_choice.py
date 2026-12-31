import mlx.core as mx
import numpy as np
import pytest

from fastcycle import context_choice as head
from fastcycle import study_context as study
from fastcycle.options import Encoded


def test_option_means_exclude_eos_and_recover_original_order():
    example = Encoded([1, 2], [[3, 4, 9], [5, 9], [6, 7, 8, 9]])
    views = []
    for order in [(0, 1, 2), (2, 1, 0)]:
        seq, ends = example.ordered(order)
        vectors = np.array(seq, dtype=np.float32)[:, None]
        views.append(head.pool(vectors, example, ends))
    np.testing.assert_array_equal(views[0], views[1])
    np.testing.assert_allclose(views[0][:, 1, 0], [3.5, 5, 7])
    np.testing.assert_allclose(views[0][:, 2, 0], [5.25, 7.5, 10.5])
    x = head.normalize(np.array(views))
    np.testing.assert_array_equal(x[:, 0], np.zeros(3))
    assert np.isfinite(x).all()


def test_masked_gradient_matches_finite_differences():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(2, 3, 4))
    a = rng.normal(size=(4, 3))
    b = rng.normal(size=(3, 1))
    base = np.array([[0.3, 0.4, -np.inf], [-0.1, 0.2, 0.3]])
    y = np.array([1, 0])
    _, grad = head.gradient(x, base, y, [a, b])
    for param, g in zip([a, b], grad, strict=True):
        for slot in np.ndindex(param.shape):
            old = param[slot]
            param[slot] = old + 1e-5
            hi = head.gradient(x, base, y, [a, b])[0]
            param[slot] = old - 1e-5
            lo = head.gradient(x, base, y, [a, b])[0]
            param[slot] = old
            assert g[slot] == pytest.approx((hi - lo) / 2e-5, abs=1e-8)
    base[0, 2] = -np.inf
    assert head.decisions(base, np.zeros_like(base), np.zeros_like(base))['mean'] == [1, 2]


def test_extract_aligns_pairs_and_preserves_input_order(tmp_path):
    class Tiny:
        def features(self, ids):
            return mx.broadcast_to(ids[:, :, None].astype(mx.float32), (*ids.shape, head.DIM))

        def option(self, x):
            return x[:, :, :1]

    a = Encoded([4, 3], [[2, 2, 7], [3, 8]])
    b = Encoded([1], [[1, 4], [5, 5]])
    items = [a, b] * 10
    progress = []
    path = tmp_path / 'features.npy'
    base, padded = head.extract(Tiny(), items, path, lambda: None, lambda *a: progress.append(a))
    assert progress[-1] == (20, 20)
    assert padded >= 2 * sum(map(len, items))
    np.testing.assert_array_equal(base[:, :2], np.array([[7, 8], [4, 5]] * 10))
    assert np.isneginf(base[:, 2:]).all()
    x = np.load(path, allow_pickle=False)
    assert not x[:, 2:].any()
    assert x.shape == (20, 8, 2304)
    for indices in head.groups([Encoded([1] * 1018, [[4, 2], [5, 2]])] * 8):
        assert len(indices) == 2


def test_adam_step_and_bounds():
    rng = np.random.default_rng(301)
    params = head.initial(rng)
    moments = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    x = rng.standard_normal((4, 2, head.WIDTH), dtype=np.float32)
    y = np.array([0, 1, 0, 1])
    base = np.zeros((4, 2), dtype=np.float32)
    first, grads = head.gradient(x, base, y, params)
    head.adam(params, grads, moments, 1)
    assert head.gradient(x, base, y, params)[0] < first
    assert all(w.dtype == np.float32 for w in params)
    with pytest.raises(ValueError):
        head.decisions(base, base + 1.1, base)


def test_gate_rejects_subgroup_regression():
    def group(n):
        return dict(correct=dict(control=30, mean=n, first=31, second=32))

    assert study.advance(group(38), group(33), group(30))
    assert not study.advance(group(38), group(39), group(29))
    assert not study.advance(group(37), group(34), group(33))
