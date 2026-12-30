from collections import Counter

import numpy as np
import pytest

from fastcycle import cache_data as data
from fastcycle import study_cache as study


def test_identical_direct_and_cached_exposures():
    assert data.HEADER not in data.prior.HEADERS
    for seed in data.SEEDS_NEW:
        varied = list(data.sequence('varied', seed))
        assert varied == list(data.sequence('direct', seed))
        assert [x for x, _ in varied] == [x for x, _ in data.sequence('fixed', seed)]
        counts = Counter((i, f) for ids, f in varied for i in ids)
        assert counts == {(i, f): 8 for i in range(240) for f in range(4)}
    with pytest.raises(ValueError):
        list(data.sequence('direct', data.prior.SEEDS[0]))


def test_question_rewrites_and_scoring():
    assert data.rewrite('Who wrote this short story?') == (
        'who wrote',
        'Name the person who wrote this short story.',
    )
    assert data.rewrite('What is it?') is None
    assert data.rewrite('Who won the initial game? Why?') is None
    rows = [
        dict(method='causal', stop_reason='complete', generated=' A ', generated_tokens=1)
        for _ in range(1056)
    ]
    for i in range(4):
        rows[i * 240 + i].update(stop_reason='token_limit', generated_tokens=16)
    _, m = study.measure(rows, ['a'] * 1056)
    assert m == dict.fromkeys(study.MEASURES[:4], 239) | dict(all_four=236, omitted=96, cutoffs=4)
    rows[-1]['method'] = 'option'
    with pytest.raises(ValueError):
        study.measure(rows, ['a'] * 1056)


def test_tiny_cached_prefix_matches_full_gradients():
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from fastcycle.align_worker import sparse_loss
    from fastcycle.cache_worker import cache_prefix, suffix_loss
    from fastcycle.low_rank import attach
    from slm.model import LanguageModel, ModelConfig

    mx.random.seed(123)
    net = LanguageModel(ModelConfig(vocab_size=32, dim=16, heads=2, layers=12, hidden=24))
    attach(net, 6, 2)
    raw = np.random.default_rng(42).integers(0, 32, (2, 8, 128), dtype=np.int32)
    calls = []
    cache = cache_prefix(net, raw, lambda: calls.append(1))
    assert len(calls) == 2 and cache.nbytes == 16 * 127 * 16 * 4
    indices = mx.array([7, 3, 4, 0, 2, 6, 1, 5])
    x = mx.array(raw[1, :, :-1])[indices]
    h = cache[indices + 8]
    args = (mx.array([3, 5, 199, 512]), mx.array([5, 2, 1, 0]), mx.array([1.0, 1.0, 1.0, 0.0]))
    original, g0 = nn.value_and_grad(net, sparse_loss)(net, x, *args)
    result, g1 = nn.value_and_grad(net, suffix_loss)(net, h, *args)
    assert original.item() == pytest.approx(result.item(), abs=1e-6)
    a, b = map(lambda g: dict(tree_flatten(g)), (g0, g1))
    assert a.keys() == b.keys() and len(a) == 36
    for k in a:
        np.testing.assert_allclose(np.array(a[k]), np.array(b[k]), atol=1e-6)


def test_implementation_drift_is_visible():
    a = ({'x': np.ones((2, 2))}, np.zeros((2, 2)), {})
    b = ({'x': np.eye(2)}, np.eye(2), {})
    assert study.differences(a, b) == dict(
        max_loss=1.0, max_norm=1.0, unequal_losses=1, unequal_norms=1, unequal_tensors=1, max_weight=1.0
    )
