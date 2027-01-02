import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import pytest

from fastcycle import quota_panel
from fastcycle.joint_model import JointModel
from fastcycle.joint_worker import make_step
from fastcycle.retention_worker import objective, retention_loss, verify_teacher
from slm.model import ModelConfig


@pytest.mark.parametrize('pairs', [1, 2, 8])
def test_weighted_distillation_and_gradients(pairs):
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(2, pairs * 2, 8))
    a[:, 5:] = b[:, 5:] = -1e9
    pooled = b.reshape(pairs, 2, 8).mean(1)
    y = (pooled.argmax(axis=1) + np.arange(pairs) % 2) % 5
    targets = np.repeat(y, 2)
    weight = np.repeat(np.where(pooled.argmax(1) == y, 0.75, 0.25), 2)[:, None]
    p = np.exp(a) / np.exp(a).sum(1, keepdims=True)
    ref = np.exp(pooled) / np.exp(pooled).sum(1, keepdims=True)
    goal = weight * np.repeat(ref, 2, axis=0) + (1 - weight) * np.eye(8)[targets]
    expected = -(goal * np.log(np.maximum(p, 1e-30))).sum(1).mean()
    args = mx.array(a, dtype=mx.float32), mx.array(b, dtype=mx.float32), mx.array(targets, dtype=mx.int32)
    assert retention_loss(*args).item() == pytest.approx(expected, abs=1e-6)
    for grad in [
        mx.grad(retention_loss, argnums=(0, 1)),
        mx.compile(mx.grad(retention_loss, argnums=(0, 1))),
    ]:
        student, teacher = grad(*args)
        np.testing.assert_allclose(np.array(student), (p - goal) / len(a), atol=1e-6)
        np.testing.assert_array_equal(np.array(teacher), np.zeros_like(b))


def test_compiled_step_keeps_teacher_frozen(tmp_path):
    mx.random.seed(42)
    cfg = ModelConfig(vocab_size=64, dim=32, layers=2, heads=2, hidden=64, context=16)
    student = JointModel(cfg, 1)
    teacher = JointModel(cfg, 1)
    path = tmp_path / 'initial.safetensors'
    student.save_weights(str(path))
    teacher.load_weights(str(path))
    teacher.eval()
    teacher.freeze()
    opt = optim.AdamW(learning_rate=1e-4, bias_correction=True)
    opt.init(student.trainable_parameters())
    step = make_step(student, opt, objective(teacher))
    x = mx.array([[1, 2, 3, 4, 5, 6], [1, 2, 6, 5, 4, 3]])
    labels = mx.array([[0, 2, 3, 4, 5, -1, -1, -1, -1], [0, 5, 4, 3, 2, -1, -1, -1, -1]])
    for _ in range(2):
        loss, norm = step(mx.array(1e-4), x, labels)
        mx.eval(opt.state, student.parameters(), loss, norm)
        assert np.isfinite(loss.item()) and norm.item() > 0
    verify_teacher(teacher, path)
    with pytest.raises(ValueError, match='weights changed'):
        verify_teacher(student, path)


def test_quota_block_before_shuffle_and_sibling_conflicts():
    quotas = {'a': 3, 'b': 1}
    table = {k: dict(counts={'eligible_rows': n}, groups=n, upper=n, rows=n) for k, n in [('a', 3), ('b', 2)]}
    rows = [(s, str(i), 'q' + str(i), 0, str(i)) for i, s in enumerate('aaabb')]
    with pytest.raises(ValueError, match='for b'):
        quota_panel.select(rows, table, 5, {'a': 1, 'b': 3})
    assert [r[1] for r in rows] == list('01234')
    assert len(quota_panel.select(rows.copy(), table, 5, quotas)) == 4
    rows[0] = (*rows[0][:-1], rows[1][-1])
    with pytest.raises(ValueError, match='independent panel'):
        quota_panel.select(rows, table, 5, quotas)


def test_prefix_cannot_pass_as_a_full_replay():
    from fastcycle.study_tandem import TRACKS, rate
    from tools.rival_report import replay, replay_prefix

    class Stream:
        def batch(self, name, step):
            return 'language', None, {'example': 20}, 3

    streams = {k: Stream() for k in TRACKS}
    first = next(iter(TRACKS))
    row = dict(
        track=first,
        step=1,
        tokens=20,
        task='language',
        targets=3,
        lr=rate(first, 0, 0),
        loss=1,
        norm=0.1,
        elapsed=0.2,
        seconds=0.2,
    )
    assert replay_prefix([row], streams, {}, 1850)[first]['step'] == 1
    with pytest.raises(ValueError, match='Incomplete time allocation'):
        replay([row], streams, {}, 1850)
    with pytest.raises(ValueError, match='Incorrect time allocation'):
        replay_prefix([row, row], streams, {}, 1850)


@pytest.mark.parametrize('bad', ['decision', 'time', 'optimizer', 'probe', 'monitor', 'exposure'])
def test_interrupted_receipt_rejects_partial_claims(bad):
    import json

    from tools.retention_evidence import PRIOR, ROOT, check

    receipt, result, prior = [
        json.loads(p.read_bytes())
        for p in [ROOT / 'preparation.json', ROOT / 'aggregate.json', PRIOR / 'aggregate.json']
    ]
    check(receipt, result, prior)
    track = result['tracks']['351m']
    if bad == 'decision':
        result['advance'] = {'351m': True}
    elif bad == 'time':
        track['share_percent'] = 75
    elif bad == 'optimizer':
        del track['saved'][0]['hashes']['optimizer.npz']
    elif bad == 'probe':
        track['blind']['step'] = track['cumulative_step']
    elif bad == 'monitor':
        result['monitor_steps'] = result['steps'] + 1
    else:
        track['tokens'] += 1
    with pytest.raises(ValueError):
        check(receipt, result, prior)
