import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import pytest

from fastcycle import position_head as head
from fastcycle import position_worker
from fastcycle import study_position as study
from fastcycle.joint_worker import make_step
from fastcycle.prompt_readout import loss
from slm.model import LanguageModel, ModelConfig
from tools import cycle_health


def test_positions_match_compact_targets_and_reset(tmp_path):
    mx.random.seed(42)
    model = LanguageModel(ModelConfig(vocab_size=32, dim=16, heads=2, layers=1, hidden=24))
    model.freeze()
    layer = head.create(True, 16, 8)
    opt = optim.AdamW(learning_rate=0.003)
    opt.init(layer.trainable_parameters())
    step = make_step(layer, opt, lambda m, *args: loss(m, model.embedding, *args))
    z = mx.random.normal((2, 9, 16))
    fields = mx.random.normal((2, 3, 16))
    for _ in range(3):
        value, norm = step(
            mx.array(0.003), z, fields, mx.ones((2, 9), dtype=mx.int32), mx.full((2, 9), 1 / 9)
        )
        mx.eval(value, norm, layer.parameters(), opt.state)
        assert np.isfinite(value.item())
    path = str(tmp_path / 'position.safetensors')
    layer.save_weights(path)
    assert set(mx.load(path)) == {'left', 'right', 'gate'}
    reloaded = head.create(True, 16, 8)
    reloaded.load_weights(path)
    expected = np.array(layer(z, fields))
    for _ in range(2):
        apply = head.bind(reloaded, fields, True)
        actual = np.array(mx.stack([apply(z[:, i]) for i in range(9)], axis=1))
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
        for _ in range(7):
            apply(z[:, 0])
        with pytest.raises(ValueError):
            apply(z[:, 0])
    layers = {'base-b1': head.create(False, 16, 8), 'position-a2': reloaded}
    for j in (0, 12):
        row = position_worker.compare(
            model, layers, {'a': fields, 'b': fields}, [[3], [9, 4, 8]], lambda: None, {0}, j
        )
        assert row['ids'] == row['reference']


def test_position_gate_requires_fewer_stops_and_protected_accuracy():
    scores = {}
    for i in '1234':
        for name in study.KINDS:
            scores[name + i] = {
                s: {
                    k: dict(pairs=1, other=2, correct=10, cutoffs=int(name == 'base'))
                    for k in study.data.FORMS
                }
                for s in ('taught', 'omitted')
            }
    d = study.decision(scores, '1234')
    assert d['passed'] and d['sign_probability'] == 0.125 and d['wins'] == 4
    scores['position2']['taught']['changed']['other'] = 3
    assert not study.decision(scores, '1234')['passed']


def test_position_monitor_counts_each_cohort_and_suppresses_early_global_eta():
    reader = cycle_health.reader(study.ROOT / '.agents/skills/read-training-status/scripts/status.py')
    assert reader.planned_updates(dict(module=study.__name__, recipe=study.RECIPE)) == 12288
    assert (
        study.END == study.RECIPE['cutoff']
        and len(study.names('authors')) == len(study.names('neighbors')) == 16
    )
    for i, name in enumerate(study.ARMS):
        state = dict(phase='position')
        reader.learning_progress(state, dict(arm=name, step=i * 384 + 1))
        assert state['training_tags']['arm'] == name
    for key, done in [('authors', 16), ('neighbors', 32)]:
        state = dict(
            phase='position',
            training_counts=dict(planned=32, completed=done),
            heartbeat_age_seconds=2,
            budget_seconds_remaining_now=2200,
        )
        reader.learning_progress(state, dict(arm=key, stage='probe', completed=200, total=1152))

        def sample(n):
            return dict(
                active=True,
                run='p',
                worker='position',
                phase='position',
                sample_time=n * 1.1,
                progress=dict(completed=n, total=1152),
                evaluation_tags=state['evaluation_tags'],
            )

        r = cycle_health.shared_probe(state, sample(200), [sample(8), sample(104)])
        assert r['cohort'] == key and r['answers_completed'] == 3200
        assert ('estimated_spare_seconds' in r) == (key == 'neighbors')
