from contextlib import nullcontext

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from fastcycle import rival_worker as worker
from fastcycle import study_rival as study
from fastcycle import tandem_worker as base
from fastcycle.joint_model import JointModel
from fastcycle.options import Encoded
from tools.screen_report import read


def test_pooled_loss_uses_restored_coordinates_and_hardest_negative():
    x = mx.array([[3.0, 0.0, 1.0, -1e9], [1.0, 2.0, -3.0, -1e9]])
    y = mx.array([0, 0])
    expected = np.log(np.exp(2) + np.exp(1) + np.exp(-1)) - 2 + 0.5 * np.logaddexp(-1, 0)
    assert worker.pooled_loss(x, y).item() == pytest.approx(expected)
    assert worker.pooled_loss(x[::-1], y).item() == pytest.approx(expected)
    grad = np.array(mx.grad(worker.pooled_loss)(x, y))
    assert np.isfinite(grad).all() and (grad[:, -1] == 0).all()
    assert grad[0, 0] < 0 and grad[0, 1] > grad[0, 2] > 0
    np.testing.assert_array_equal(grad[0], grad[1])


def test_exclude_siblings_and_diagnostics(monkeypatch):
    from fastcycle.retired_practice import Exclusions

    monkeypatch.setattr(study.data, 'identity', lambda p: p.split('/')[0])
    monkeypatch.setattr(study.data, 'body_key', lambda p: None)
    items = [
        ('a', 'diagnostic/1'),
        ('b', 'diagnostic/2'),
        ('b', 'other'),
        ('c', 'used/1'),
        ('d', 'practice'),
        ('e', 'novel'),
    ]
    rows = [('race', i, dict(group=g, prompt=p, answer='ignored')) for i, (g, p) in enumerate(items)]
    blocked, found = study.blocked_rows(
        rows,
        {('race', 0)},
        (set(), set(), set()),
        Exclusions([('practice-group', ['practice'])]),
        set(),
        {'used'},
    )
    assert found == [['a', 'diagnostic/1']]
    assert {'a', 'b', 'c', 'd'} <= blocked and 'e' not in blocked
    with pytest.raises(ValueError):
        study.blocked_rows(rows, {('race', 999)}, (set(), set(), set()), None, set(), set())


def test_resume_matches_uninterrupted_choice_and_language_steps(tmp_path, monkeypatch):
    from slm import model

    class Tiny:
        def __init__(self):
            self.rng = np.random.default_rng(42)

        def batch(self, n):
            x = self.rng.integers(1, 16, size=(n, 8), dtype=np.int32)
            self.last_batch_source_tokens = {'fake': x.size}
            return x, x, np.ones(x.shape, np.float32), np.ones(x.shape, np.float32)

    class Monitor:
        def span(self, name):
            return nullcontext()

    cfg = model.ModelConfig(vocab_size=16, dim=16, heads=2, layers=4, hidden=24)
    count = sum(v.size for _, v in tree_flatten(JointModel(cfg, 4).parameters()))
    monkeypatch.setattr(model, 'ModelConfig', lambda **kw: cfg)
    monkeypatch.setattr(base, 'sampler', lambda *args: Tiny())
    monkeypatch.setattr(base, 'DATA', tmp_path)
    monkeypatch.setattr(base.shutil, 'disk_usage', lambda p: type('Disk', (), {'free': 100 * 2**30}))
    (tmp_path / 'tokenizer.json').write_text('{}')
    monkeypatch.setitem(study.prior.TRACKS['351m'], 'parameters', count)
    buckets = {('qasc', 128): [(Encoded([5, 6], [[1], [2], [3], [4]]), 2)]}
    original = base.Track(tmp_path, '351m', buckets, dict(plan_sha256='a'))
    for _ in range(7):
        original.update(Monitor())
    original.save()
    state = read(original.folder / 'checkpoint-0000007/state.json')
    monkeypatch.setattr(study, 'PARENT', original.folder)
    monkeypatch.setattr(study, 'validate_parent', lambda: state)
    new = tmp_path / 'new'
    new.mkdir()
    track = worker.Track(new, '351m', buckets, dict(plan_sha256='b'))
    assert track.local() == dict(step=0, tokens=0, seconds=0.0, saved=0)
    for task in ('choice', 'language'):
        a, b = [t.update(Monitor()) for t in (original, track)]
        assert b['task'] == task
        assert all(a[k] == b[k] for k in ('step', 'loss', 'lr', 'norm', 'targets', 'tokens'))
    track.save()
    assert track.local()['saved'] == 2
    for obj in [lambda t: t.model.parameters(), lambda t: t.opt.state]:
        left, right = [dict(tree_flatten(obj(t))) for t in (original, track)]
        assert left.keys() == right.keys()
        for k, v in left.items():
            np.testing.assert_array_equal(np.array(v), np.array(right[k]))


@pytest.mark.parametrize('size', [2, 4, 8, 16])
@pytest.mark.parametrize('fn', [worker.pooled_loss, worker.consistent_loss])
def test_order_gradients_against_independent_numpy(fn, size):
    values = np.tile([[2.0, 0.5, 1.0, -1e9], [0.0, 2.0, -1.0, -1e9]], (size // 2, 1))

    def ref(x):
        mean = x.reshape(-1, 2, 4).mean(axis=1)
        if fn is worker.pooled_loss:
            return (
                np.log(np.exp(mean).sum(axis=1))
                - mean[:, 0]
                + 0.5 * np.logaddexp(mean[:, 1:].max(axis=1) - mean[:, 0], 0)
            ).mean()
        logp = x - np.log(np.exp(x).sum(axis=1, keepdims=True))
        p = np.exp(logp)
        mixed = p.reshape(-1, 2, 4).mean(axis=1).repeat(2, axis=0)
        return (-logp[:, 0] + 0.25 * (p * (logp - np.log(np.maximum(mixed, 1e-30)))).sum(axis=1)).mean()

    diff = np.zeros_like(values)
    for i, j in np.ndindex(values.shape):
        h = np.zeros_like(values)
        h[i, j] = 1e-5
        diff[i, j] = (ref(values + h) - ref(values - h)) / 2e-5
    x = mx.array(values, dtype=mx.float32)
    y = mx.zeros(size, dtype=mx.int32)
    assert fn(x, y).item() == pytest.approx(ref(values), abs=1e-6)
    for grad in (mx.grad(fn), mx.compile(mx.grad(fn))):
        np.testing.assert_allclose(np.array(grad(x, y)), diff, atol=2e-6)
