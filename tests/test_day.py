import json

import mlx.core as mx
import numpy as np
import pytest

from fastcycle import cpu_reserve, study_day
from tools import cycle_health


def telemetry():
    return dict(
        ac=True,
        seconds=275,
        samples=6,
        continuous=True,
        normal=True,
        thermal='normal',
        percent=36,
        delta_points=1,
        flow_w=11,
        gpu_percent=97,
    )


class Clock:
    def __init__(self):
        self.now = 200

    def time(self):
        return self.now

    monotonic = time

    def sleep(self, n):
        self.now += n


def test_recharge_and_sustained_cpu_admission():
    row = telemetry()
    assert cpu_reserve.action(row, True) == 'run'
    for k, v in [
        ('ac', False),
        ('continuous', False),
        ('samples', 3),
        ('seconds', 179),
        ('thermal', 'serious'),
        ('percent', 25),
    ]:
        assert cpu_reserve.action(row | {k: v}) == 'stop'
    for k, v in [('percent', 30), ('flow_w', -16), ('normal', False)]:
        assert cpu_reserve.action(row | {k: v}) == 'rest'
    assert cpu_reserve.action(row | {'percent': 34}, True) == 'rest'
    assert cpu_reserve.action(row | {'flow_w': -8}) == 'pace'


def test_rest_consumes_budget_and_never_escapes_stop(tmp_path):
    clock = Clock()
    rows = iter([36, 30, 31, 34, 35, 25])
    guard = cpu_reserve.Guard(
        tmp_path, lambda: None, 300, clock, lambda t: dict(**telemetry(), ts=t) | {'percent': next(rows)}
    )
    guard()
    clock.sleep(10)
    guard()
    assert clock.time() == 240
    clock.sleep(10)
    with pytest.raises(ValueError, match='reserve exhausted'):
        guard()
    log = [json.loads(line)['state'] for line in (tmp_path / 'battery.jsonl').read_text().splitlines()]
    assert log == ['run', 'rest', 'rest', 'rest', 'run', 'stop']


def test_cpu_cutoff_and_cpu_plan_status(tmp_path):
    clock = Clock()
    guard = cpu_reserve.Guard(
        tmp_path, lambda: None, 212, clock, lambda t: telemetry() | {'percent': 36 if t == 200 else 30}
    )
    guard()
    clock.sleep(10)
    with pytest.raises(ValueError, match='cutoff'):
        guard()
    assert clock.time() == 212
    reader = cycle_health.reader(study_day.ROOT / '.agents/skills/read-training-status/scripts/status.py')
    assert reader.planned_updates(dict(module=study_day.__name__, recipe=study_day.RECIPE)) == 6144
    assert study_day.RECIPE['device'] == 'cpu'
    assert study_day.RECIPE['cutoff'] > study_day.original.END


@pytest.mark.parametrize('extra', [False, True])
def test_compiled_cpu_prefix_update(extra):
    import mlx.optimizers as optim

    from fastcycle.binding_data import arguments, branches, discriminative_loss
    from fastcycle.cache_worker import prefix, suffix_loss
    from fastcycle.joint_worker import make_step
    from fastcycle.low_rank import attach
    from slm.model import LanguageModel, ModelConfig

    assert mx.default_device() == mx.cpu
    mx.random.seed(2)
    net = LanguageModel(ModelConfig(vocab_size=32, dim=16, heads=2, layers=12, hidden=24))
    attach(net, 6, 2)
    net.train()
    optimizer = optim.AdamW(learning_rate=3e-4, betas=[0.9, 0.95], weight_decay=0.01, bias_correction=True)
    optimizer.init(net.trainable_parameters())
    ids = np.array([[1, 5, 7 + i, 2, 0] for i in range(8)], dtype=np.int32)
    mask = np.tile(np.array([0, 0, 1, 1, 0], dtype=np.int32), (8, 1))
    table = branches([dict(kind='year')] * 8, (ids[None], mask[None]))
    args = arguments(ids, mask, range(8), table)
    h = prefix(net, mx.array(ids[:, :-1]))
    step = make_step(net, optimizer, discriminative_loss if extra else suffix_loss)
    for i in range(2):
        loss, norm = step(mx.array(3e-4), h, *map(mx.array, args if extra else args[:3]))
        mx.eval(loss, norm, net.trainable_parameters(), optimizer.state)
        assert np.isfinite(loss.item()) and np.isfinite(norm.item()) and norm.item() > 0
        assert optimizer.state['step'].item() == i + 1
