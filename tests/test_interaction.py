from types import SimpleNamespace

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import pytest

from fastcycle import interaction_head as head
from fastcycle import study_interaction as study
from fastcycle.joint_worker import make_step
from tools import cycle_health


def test_cropping_preserves_ends_and_reports_loss():
    fake = SimpleNamespace(encode=lambda x: SimpleNamespace(ids=[ord(v) for v in x]))
    s, o, c = head.pack(
        fake,
        [
            'Fill in the blank with the correct option.\n\n'
            + ('a' * 100)
            + 'x\nOptions: '
            + ('b' * 40)
            + 'z;yes'
        ],
    )
    assert c == dict(clipped=dict(stems=1, options=1), rows=1, tokens=123, choices=2)
    assert s[0, -1] == ord('x') and o[0, 0, -1] == ord('z') and not o[0, 2:].any()
    with pytest.raises(ValueError):
        head.crop([0], 24)


@pytest.mark.parametrize('attention', [False, True])
def test_masked_head_update_order_and_reload(tmp_path, attention):
    mx.random.seed(23)
    table = mx.array(head.tables(np.random.default_rng(42).normal(size=(12, 16)).astype(np.float32)))
    model = head.create(attention)
    opt = optim.AdamW(learning_rate=0.001, bias_correction=True)
    opt.init(model.trainable_parameters())
    step = make_step(model, opt, head.objective)
    s = mx.array([[1, 2, 0], [4, 2, 3]])
    o = mx.array([[[1, 8, 2], [4, 0, 0], [0, 0, 0]], [[4, 2, 0], [8, 6, 9], [7, 0, 0]]])
    logits = mx.array([[0.0, 1.0, -float('inf')], [2.0, 0.0, 1.0]])
    assert np.all(np.array(model(table, s, o)) == 0)
    for _ in range(3):
        value, norm = step(mx.array(0.001), table, s, o, logits, mx.array([0, 2]))
        mx.eval(value, norm, model.parameters(), opt.state)
        assert np.isfinite(value.item()) and norm.item() > 0
    before = np.array(model(table, s, o))
    assert np.any(before != 0) and before[0, 2] == 0
    path = str(tmp_path / 'head.safetensors')
    model.save_weights(path)
    restored = head.create(attention)
    restored.load_weights(path)
    np.testing.assert_allclose(np.array(restored(table, s, o[:, ::-1, :]))[:, ::-1], before, atol=1e-6)
    padded = mx.concatenate([s, mx.zeros((2, 4), dtype=mx.int32)], axis=1)
    np.testing.assert_allclose(np.array(restored(table, padded, o)), before, atol=1e-6)
    np.testing.assert_allclose(np.array(restored(table, s, o[:, :2])), before[:, :2], atol=1e-6)


def test_residual_clipping_and_average():
    logits = np.array([[0.2, 0.0, -np.inf]])
    x = {k: np.array([[0.0, float(k.endswith('1')), 0.0]]) for k in study.ARMS}
    result = head.decisions(logits, x)
    assert result['control'] == result['attention2'] == [0]
    assert result['uniform'] == result['attention'] == [1]
    x['attention2'][0, 2] = 0.1
    with pytest.raises(ValueError):
        head.decisions(logits, x)


def test_controlled_order_advancement_and_reader():
    reader = cycle_health.reader(study.ROOT / '.agents/skills/read-training-status/scripts/status.py')
    assert reader.planned_updates(dict(module=study.__name__, recipe=study.RECIPE)) == 4500
    for i, k in enumerate(study.ARMS):
        state = dict(phase='interaction')
        reader.learning_progress(state, dict(arm=k, step=i * 1125 + 1))
        assert state['training_tags']['arm'] == k
        reader.learning_progress(state, dict(arm=k, stage='probe', completed=723, total=723))
        assert state['evaluation_tags'] == dict(arm=k, stage='probe')
        batches = list(study.batches(study.seed_for(k), 23943))
        assert len(batches) == 1125 and len(batches[-1]) == 7
        np.testing.assert_array_equal(np.sort(np.concatenate(batches[:375])), np.arange(23943))
    a = dict(correct=dict(attention=371, control=363, uniform=370, attention1=364, attention2=364))
    assert study.advance(a, a, a)
    assert not study.advance(a, a, dict(correct=dict(attention=103, control=104)))
    a['correct']['uniform'] = 371
    assert not study.advance(a, a, a)
