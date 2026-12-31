import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fastcycle import scale_worker, shared_prefix
from fastcycle import study_scale as study
from fastcycle.prompt_readout import rms
from fastcycle.scale_head import ScaledSelector
from slm.model import LanguageModel, ModelConfig
from tools import cycle_health


def backbone():
    mx.random.seed(123)
    model = LanguageModel(ModelConfig(vocab_size=32, dim=16, heads=2, layers=2, hidden=24))
    model.eval()
    model.freeze()
    return model


def test_branch_matches_direct_with_stops_and_independent_heads():
    model = backbone()
    heads = {'base': lambda x: x, 'negative': lambda x: -x, 'constant': lambda x: mx.zeros_like(x)}
    prompts = [[4, 7], [2], [8, 20, 7, 5]]
    args = (prompts, 6, lambda: None, {0})
    expected = scale_worker.direct(model, heads, *args)
    assert expected['constant'] == [[], [], []]
    assert expected['base'] != expected['negative']
    assert shared_prefix.branch(model, heads, *args) == expected
    assert shared_prefix.branch(model, dict(reversed(heads.items())), *args) == expected
    stop = next(seq[0] for seq in expected['base'] if seq)
    mixed = (prompts, 6, lambda: None, {stop})
    assert shared_prefix.branch(model, heads, *mixed) == scale_worker.direct(model, heads, *mixed)
    for j in (0, 12, 13):
        r = scale_worker.compare(model, heads, prompts, lambda: None, {0}, j)
        assert r['offset'] == 8 * j
        if j == 13:
            assert set(r) == {'offset', 'shared', 'ids'}
        else:
            assert r['direct_first'] == (j == 0)
            assert r['reference'] == r['ids']


def test_rejects_bad_inputs_and_stops_on_drift(monkeypatch):
    net = backbone()
    heads = {'h': lambda x: x}
    for prompts in ([], [[]], [[1] * net.config.context]):
        with pytest.raises(ValueError):
            shared_prefix.branch(net, heads, prompts, 1, lambda: None, {})
    monkeypatch.setattr(scale_worker, 'direct', lambda *args: {})
    with pytest.raises(ValueError, match='Diverging'):
        scale_worker.compare(net, heads, [[1]], lambda: None, {0}, 0)


@pytest.mark.parametrize('scale', [True, False])
def test_gradient_and_projection_scale(scale, tmp_path):
    mx.random.seed(22)
    layer = ScaledSelector(scale, 16, 8)
    marker = mx.random.normal((2, 16))
    layer.gate = mx.random.normal((16, 2)) * 0.1
    expected = mx.softmax((rms(marker) @ layer.gate) / (4 if scale else 1), axis=-1)
    np.testing.assert_allclose(np.array(layer.weights(marker)), np.array(expected))
    _, grad = nn.value_and_grad(layer, lambda m: mx.sum(m.weights(marker)[:, 0]))(layer)
    assert np.abs(np.array(grad['gate'])).sum() > 0
    file = str(tmp_path / 'weights.safetensors')
    layer.save_weights(file)
    restored = ScaledSelector(scale, 16, 8)
    restored.load_weights(file)
    assert set(mx.load(file)) == {'left', 'right', 'gate'}
    np.testing.assert_array_equal(np.array(restored.weights(marker)), np.array(expected))


def test_paired_gate_and_reader():
    reader = cycle_health.reader(study.ROOT / '.agents/skills/read-training-status/scripts/status.py')
    assert reader.planned_updates(dict(module=study.__name__, recipe=study.RECIPE)) == 9216
    state = dict(phase='scale')
    fits, metrics, pairs = {}, {}, {}
    for i, name in enumerate(study.ARMS):
        reader.learning_progress(state, dict(arm=name, step=i * 384 + 1))
        assert state['training_tags']['arm'] == name
        seed, fold, scaled = study.spec(name)
        assert seed == 311231 + i // 4 and fold in 'ab'
        fits[name] = dict(gates=[[0.9, 0.1], [0.1, 0.9]] if scaled else [[0.5, 0.5], [0.5, 0.5]])
        metrics[name] = {
            s: {k: dict(pairs=int(scaled), other=int(not scaled)) for k in study.data.FORMS}
            for s in ('taught', 'omitted')
        }
        pairs[name] = [int(scaled)] + [0] * 47
    reader.learning_progress(state, dict(stage='probe', completed=8, total=1152))
    assert state['evaluation_tags'] == dict(stage='probe', arm='all')
    outcome = study.analyze(fits, metrics, pairs)
    assert outcome['promising'] and outcome['sign_probability'] == 0.03125
    assert outcome['median_change'] == 2
    for i in '12':
        fits['scaled-b' + i]['gates'][1] = [0.11, 0.89]
    assert not study.analyze(fits, metrics, pairs)['promising']
