import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import pytest

from fastcycle.conditional_worker import conditional_loss, objective, stream
from fastcycle.joint_model import JointModel
from fastcycle.joint_worker import make_step
from slm.model import ModelConfig


@pytest.mark.parametrize('pairs', [1, 2, 8])
def test_conditional_gradient_excludes_blank_and_padding(pairs):
    x = np.random.default_rng(72).normal(size=(2 * pairs, 8)).astype('f')
    x[:, 5:] = -1e9
    labels = mx.array([[y, 1, 2, 3, 4, 5, -1, -1, -1] for _ in range(pairs) for y in (2, -1)])
    full, blank = x[::2, :5], x[1::2, :5]
    expected = np.zeros_like(x)
    loss = 0.0
    for scores in [full, full - blank]:
        p = np.exp(scores) / np.exp(scores).sum(1, keepdims=True)
        loss -= 0.5 * np.log(p[:, 2]).mean()
        expected[::2, :5] += 0.5 * (p - np.eye(5)[2]) / pairs
    for fn in [mx.value_and_grad(conditional_loss), mx.compile(mx.value_and_grad(conditional_loss))]:
        got, grad = fn(mx.array(x), labels)
        assert got.item() == pytest.approx(loss, abs=1e-6)
        np.testing.assert_allclose(np.array(grad), expected, atol=1e-6)


def test_conditional_update():
    mx.random.seed(123)
    model = JointModel(ModelConfig(vocab_size=64, dim=32, layers=2, heads=2, hidden=64, context=16), 1)
    opt = optim.AdamW(learning_rate=1e-4, bias_correction=True)
    opt.init(model.trainable_parameters())
    step = make_step(model, opt, objective)
    x = mx.array([[1, 2, 3, 4, 5, 6], [1, 3, 4, 5, 6, 0]])
    labels = mx.array([[1, 2, 3, 4, 5, -1, -1, -1, -1], [-1, 1, 2, 3, 4, -1, -1, -1, -1]])
    loss, norm = step(mx.array(1e-4), x, labels)
    mx.eval(model.parameters(), opt.state, loss, norm)
    assert np.isfinite(loss.item()) and norm.item() > 0 and opt.state['step'].item() == 1


def test_math_filter_keeps_large_track_intact(monkeypatch):
    from fastcycle import conditional_worker as worker

    buckets = {('aqua_rat', 128): [None] * 6000, ('race', 512): [None]}
    monkeypatch.setattr(worker, 'Paired', lambda run, b, tok: b)
    monkeypatch.setattr(worker.base, 'Stream', lambda run, b: b)
    assert list(stream('98m', None, buckets, None)) == [('aqua_rat', 128)]
    assert stream('351m', None, buckets, None) is buckets
    with pytest.raises(ValueError, match='math pool'):
        stream('98m', None, {}, None)


@pytest.mark.parametrize(
    'lower,gap,loss,accept', [(0.01, 1, 1.02, True), (0, 1, 1, False), (1, 0, 1, False), (1, 1, 1.021, False)]
)
def test_gain_requires_improved_control_gap(lower, gap, loss, accept):
    from tools.conditional_report import decision

    scores = {
        '98m': dict(
            paired=dict(interval_pp=[lower, 5]),
            empty=dict(start=dict(full_minus_empty=2), end=dict(full_minus_empty=2 + gap)),
        )
    }
    losses = {'98m-start': 1, '98m-end': loss, '351m-start': 1, '351m-end': 0.98}
    assert decision(scores, losses, 1) == {'98m': accept, '351m': True}


@pytest.mark.parametrize('bad', ['graded', 'save', 'grant', 'probe', 'power', 'wrong_track'])
def test_stop_receipt_is_not_an_endpoint(bad):
    import json

    from tools.conditional_evidence import PRIOR, ROOT, check

    receipt, result, prior = [
        json.loads(p.read_bytes())
        for p in [ROOT / 'preparation.json', ROOT / 'aggregate.json', PRIOR / 'aggregate.json']
    ]
    check(receipt, result, prior)
    track = result['tracks']['351m']
    if bad == 'graded':
        result['graded'] = 1
    elif bad == 'save':
        track['saved'][0]['step'] = track['cumulative_step']
    elif bad == 'grant':
        result['deadline'] = result['finished']
    elif bad == 'probe':
        track['blind'] = {}
    elif bad == 'power':
        result['reason'] = 'Fresh AC PowerWatch sample required'
    else:
        track['cumulative_tokens'] -= 1
    with pytest.raises(ValueError):
        check(receipt, result, prior)
