import mlx.core as mx
import numpy as np
import pytest

from fastcycle.choice_prefix import rank
from fastcycle.joint_batch import pad
from fastcycle.joint_model import JointModel
from fastcycle.option_inference import select
from fastcycle.options import Encoded
from slm.model import ModelConfig


def model(depth=1):
    mx.random.seed(19)
    net = JointModel(ModelConfig(vocab_size=64, dim=32, heads=4, layers=3, context=1024, hidden=48), depth)
    net.eval()
    return net


def sample(length, count, seed):
    rng = np.random.default_rng(seed)
    return Encoded(
        rng.integers(1, 64, length).tolist(), [rng.integers(1, 64, 2 + i % 4).tolist() for i in range(count)]
    )


def compare(net, items):
    outputs = rank(net, items, lambda: None)
    inputs, ends = [], []
    for item in items:
        n = len(item.options)
        for order in (list(range(n)), list(reversed(range(n)))):
            ids, offsets = item.ordered(order)
            inputs.append(ids)
            ends.append(offsets)
    expected = net.rank(mx.array(pad(inputs)), mx.array(ends))
    np.testing.assert_allclose(np.asarray(outputs), np.asarray(expected), rtol=1e-5, atol=2e-6)
    for j, item in enumerate(items):
        n = len(item.options)
        a, b = [v[2 * j : 2 * j + 2, :n].tolist() for v in (outputs, expected)]
        for mode in ('forward', 'reverse', 'mean'):
            assert select(a, n, mode) == select(b, n, mode)
    return outputs


@pytest.mark.parametrize('depth', [0, 1, 2])
@pytest.mark.parametrize('lengths', [[1], [31, 8, 7], [64, 61, 65, 57, 51, 43, 17, 64]])
def test_both_orders_and_every_causal_split(depth, lengths):
    items = [sample(length, 2 + i % 7, i + 12) for i, length in enumerate(lengths)]
    compare(model(depth), items)


def test_separate_requests_and_repeated_tokens():
    net = model()
    a = sample(15, 4, 50)
    b = sample(15, 4, 51)
    b.prefix = a.prefix.copy()
    b.options[1] = a.options[1].copy()
    first = compare(net, [a, b])
    b.options[0] = [1, 2]
    second = compare(net, [a, b])
    np.testing.assert_array_equal(np.asarray(first[:2]), np.asarray(second[:2]))
    assert not mx.array_equal(first[2:], second[2:]).item()


def test_projection_positions_are_shared_only_before_noncausal_layers(monkeypatch):
    net = model(depth=1)
    items = [sample(25, 2, 21), sample(24, 3, 22)]
    width = max(map(len, items))
    history = []

    # Count the actual inputs to each projection, without timing the call.
    cls = type(net.backbone.blocks[0].attn.qkv)
    original = cls.__call__
    projections = [b.attn.qkv for b in net.backbone.blocks]

    def observe(layer, x):
        if any(layer is p for p in projections):
            history.append(tuple(x.shape[:2]))
        return original(layer, x)

    monkeypatch.setattr(cls, '__call__', observe)
    rank(net, items, lambda: None)
    assert history == [(2, 2 * width - 24), (2, 2 * width - 24), (4, width)]


def test_context_boundary_reversal_and_tie():
    net = model()
    entry = sample(1019, 2, 29)
    assert len(entry) == 1024
    compare(net, [entry])
    entry.prefix.append(1)
    with pytest.raises(ValueError, match='context'):
        rank(net, [entry], lambda: None)
    net.option.weight = mx.zeros_like(net.option.weight)
    scores = compare(net, [sample(12, 8, 39)])
    assert select(scores.tolist(), 8, 'mean') == 0


def test_input_limits_and_invalid_network():
    net = model()
    item = sample(4, 2, 3)
    for bad in [
        [],
        [item] * 9,
        [sample(256, 2, 1)] * 8,
        [sample(1, 1, 1)],
        [sample(1, 9, 1)],
        [sample(0, 2, 1)],
        [Encoded([2], [[3], [4, 5]])],
    ]:
        with pytest.raises(ValueError):
            rank(net, bad, lambda: None)
    for token in (0, -1, 64, True, 2.4):
        item.prefix[0] = token
        with pytest.raises(ValueError, match='token'):
            rank(net, [item], lambda: None)
    with pytest.raises(ValueError, match='causal'):
        rank(model(depth=3), [sample(1, 2, 2)], lambda: None)
    net.option.weight = mx.full(net.option.weight.shape, float('nan'))
    with pytest.raises(ValueError, match='Nonfinite'):
        rank(net, [sample(1, 2, 2)], lambda: None)


@pytest.mark.parametrize('when', [1, 2, 3, 4, 5])
def test_guard_interrupts_without_changing_later_predictions(when):
    calls = 0
    net = model()
    items = [sample(8, 3, 17)]

    def guard():
        nonlocal calls
        calls += 1
        if calls == when:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        rank(net, items, guard)
    assert calls == when
    compare(net, items)
