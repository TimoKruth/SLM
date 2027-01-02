from types import SimpleNamespace

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import pytest

from fastcycle import study_precision as study
from fastcycle.joint_model import JointModel
from fastcycle.precision_worker import validate
from slm.model import ModelConfig


def test_allocation():
    times = dict.fromkeys(study.ARMS, 0.0)
    assert study.pick(times) == ('98m', 'fp32')
    while (key := study.pick(times)) is not None:
        assert times[key] < 60
        times[key] += 0.31 if key[0] == '98m' else 0.81
    assert all(60 <= t < 61 for t in times.values())


def test_comparison_drops_warmup_and_incomplete_blocks():
    left = [
        dict(step=i, new_tokens=10, elapsed=2, lr=1, task='language', targets=2, batch_hash=str(i))
        for i in range(39)
    ]
    right = [dict(r, elapsed=1) for r in left[:35]]
    right[7]['elapsed'] = 90
    right[-1]['elapsed'] = 99
    result = study.speed(left, right)
    assert result == dict(steps=24, tokens=240, seconds=[48, 24], rates=[5, 10], ratio=2, interval=[2, 2])
    with pytest.raises(ValueError, match='Insufficient'):
        study.speed(left, right[:31])
    right[-1]['batch_hash'] = 'different'
    with pytest.raises(ValueError, match='Not paired'):
        study.speed(left, right)


def test_batch_hash_covers_dtype_and_shape():
    x = np.arange(6, dtype=np.int32)
    assert len({study.fingerprint([v]) for v in (x, x.reshape(2, 3), x.view(np.float32), x + 1)}) == 4


def test_state_check():
    model = JointModel(ModelConfig(vocab_size=64, dim=32, layers=2, heads=2, hidden=64, context=16), 1)
    opt = optim.AdamW(learning_rate=1e-4, bias_correction=True)
    opt.init(model.trainable_parameters())
    track = SimpleNamespace(model=model, opt=opt, state={'step': 0})
    validate(track)
    model.option.weight = mx.full(model.option.weight.shape, float('nan'))
    with pytest.raises(ValueError, match='Nonfinite'):
        validate(track)
