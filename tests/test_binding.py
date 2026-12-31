import json

import mlx.core as mx
import numpy as np
import pytest

from fastcycle import binding_data as batches
from fastcycle import study_binding as study
from tools import cycle_health


def test_prefix_competition_and_padding():
    rows = [dict(kind=k) for k in ('a', 'a', 'a', 'b', 'b')]
    ids = np.array(
        [[[1, 3, 7, 9, 0], [1, 3, 9, 0, 0], [1, 4, 9, 0, 0], [1, 3, 8, 9, 0], [1, 5, 9, 0, 0]]],
        dtype=np.int32,
    )
    masks = (ids > 1).astype(np.int32)
    paths = batches.branches(rows, (ids, masks))
    assert paths[0] == [(0, [3, 4], 0.5), (0, [7, 9], 0.5), (0, [9], 0)]
    assert paths[1][1] == (1, [7, 9], 0.5)
    assert paths[3][0] == (0, [3, 5], 1)
    _, *args = batches.arguments(ids[0], masks[0], range(5), paths)
    assert args[-1].sum() == 5

    def objective(x):
        return batches.objective(x, *map(mx.array, args))

    zeros = mx.zeros((128, 10))
    value, grad = mx.value_and_grad(objective)(zeros)
    assert value.item() == pytest.approx(np.log(10) + 0.5 * np.log(2))
    assert grad[0, 3].item() < 0 and grad[0, 4].item() > grad[0, 5].item()
    assert mx.all(grad[12:] == 0).item()
    with pytest.raises(ValueError, match='Misaligned'):
        batches.arguments(ids[0], masks[0], reversed(range(5)), paths)


def test_same_per_round_exposure_rejects_repeated_items():
    rows = [dict(kind=i % 4) for i in range(96)]
    packed = [np.zeros((4, 96, 64), dtype=np.int32)] * 2
    for seed in study.SEEDS:
        a, b = [list(batches.schedule(rows, seed, x)) for x in (False, True)]
        batches.validate(rows, packed, a, b)
        assert a != b
        a[1] = a[0]
        with pytest.raises(ValueError, match='Exposure'):
            batches.validate(rows, packed, a, b)


def test_fit_identity_and_status(tmp_path):
    reader = cycle_health.reader(study.ROOT / '.agents/skills/read-training-status/scripts/status.py')
    assert tuple(study.ARMS) == reader.BINDING_ORDER
    assert study.spec('typed-extra-b1') == (30127001, 'b', True, True)
    assert study.spec('mixed-a2') == (30127002, 'a', False, False)
    (tmp_path / 'status.json').write_text(json.dumps(dict(status='completed', phase='finished')))
    (tmp_path / 'plan.json').write_text(json.dumps(dict(module=study.__name__, recipe=study.RECIPE)))
    (tmp_path / 'results.json').write_text(json.dumps(dict(fits=dict.fromkeys(['start', *study.ARMS]))))
    result = reader.summarize(tmp_path, 1000, [])
    assert result['training_counts'] == dict(planned=16, completed=16)
    assert result['planned_updates'] == 6144


def test_gate_requires_both_seeds_and_no_loss_of_originals():
    scores = {}
    for i in '12':
        for name, extra in [('mixed', 0), ('mixed-extra', 5)]:
            scores[name + i] = dict(
                taught=dict(joint=10 + extra, original=20),
                omitted=dict(joint=0),
                wrong_target=dict(taught=30 - extra),
            )
    assert study.promising(scores)
    scores['mixed-extra1']['taught']['original'] -= 1
    assert not study.promising(scores)


def test_rest_keeps_actual_step_age_and_expires(tmp_path):
    import os

    reader = cycle_health.reader(study.ROOT / '.agents/skills/read-training-status/scripts/status.py')
    (tmp_path / 'status.json').write_text(
        json.dumps(dict(status='running', phase='binding', heartbeat=100, deadline=2000))
    )
    (tmp_path / 'authorization.json').write_text(json.dumps(dict(parent=os.getpid(), deadline=2000)))
    (tmp_path / 'battery.jsonl').write_text(
        ('x' * 4000) + '\n' + json.dumps(dict(at=492, state='rest')) + '\n'
    )
    s = reader.summarize(tmp_path, 500, [])
    assert s['heartbeat_age_seconds'] == 400 and s['battery_rest_age_seconds'] == 8
    assert 'stale_or_missing_liveness_timestamp' not in s['warnings']
    assert 'stale_or_missing_liveness_timestamp' in reader.summarize(tmp_path, 550, [])['warnings']


def test_cache_uses_only_verified_identical_frames():
    rows = [dict(kind=i % 4) for i in range(96)]
    ids = np.arange(4 * 96 * 64, dtype=np.int32).reshape(4, 96, 64)
    original = [np.concatenate([a, a]) for a in (ids, ids % 2)]
    packed = batches.training_frames(original)
    assert packed[0].shape == (4, 96, 64)
    for seed in study.SEEDS:
        for grouped in (False, True):
            for i, (frame, idx) in enumerate(batches.schedule(rows, seed, grouped)):
                expected_frame = (i // 12) % 8
                for a, b in zip(original, packed, strict=True):
                    assert a[expected_frame, list(idx)].tobytes() == b[frame, list(idx)].tobytes()
    for array in original:
        array[-1, -1, -1] ^= 1
        with pytest.raises(ValueError, match='frames differ'):
            batches.training_frames(original)
        array[-1, -1, -1] ^= 1
    with pytest.raises(ValueError, match='frame layout'):
        batches.training_frames(packed)
