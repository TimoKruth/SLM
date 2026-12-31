import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import pytest

from fastcycle import prompt_readout as head
from fastcycle import study_readout as study
from fastcycle.decoding import decode
from fastcycle.joint_worker import make_step
from slm.model import LanguageModel, ModelConfig


def tiny():
    mx.random.seed(321)
    net = LanguageModel(ModelConfig(vocab_size=32, dim=16, heads=2, layers=2, hidden=24))
    net.freeze()
    net.eval()
    return net


def inputs():
    ids = np.array([[1, 2, 3, 7, 8, 9, 0], [1, 4, 10, 9, 0, 0, 0]], dtype=np.int32)
    y = np.array([[0, 0, 0, 1, 1, 1, 0], [0, 0, 1, 1, 0, 0, 0]], dtype=np.int32)
    return ids, y, [[1, 2, 3], [1, 4]]


def test_question_boundaries_and_answer_alignment():
    x, y, qs = inputs()
    _, pooled, positions, labels, weights = study.compact(x, y, qs)
    assert pooled.sum(1).tolist() == [3, 2]
    assert positions.tolist() == [[2, 3, 4], [1, 2, 0]]
    assert labels.tolist() == [[7, 8, 9], [10, 9, 0]]
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    with pytest.raises(ValueError):
        study.compact(x, y, [qs[0] + [7], qs[1]])
    y[0, 4] = 0
    with pytest.raises(ValueError):
        study.compact(x, y, qs)


def test_no_future_or_answer_information_in_first_state_and_prompt_path():
    net = tiny()
    x, y, qs = inputs()
    z, q, *_ = head.cache(net, study.compact(x, y, qs), lambda: None)
    x[y > 0] = 15
    changed, means, *_ = head.cache(net, study.compact(x, y, qs), lambda: None)
    np.testing.assert_array_equal(np.array(z[:, 0]), np.array(changed[:, 0]))
    np.testing.assert_array_equal(np.array(q), np.array(means))
    assert not np.array_equal(np.array(z[:, 1]), np.array(changed[:, 1]))


@pytest.mark.parametrize('persistent', [True, False])
def test_compiled_update_reloading_and_incremental_decode(tmp_path, persistent):
    net = tiny()
    x, y, qs = inputs()
    cache = head.cache(net, study.compact(x, y, qs), lambda: None)
    layer = head.Readout(persistent, dim=16, width=8)
    original = np.array(net.embedding.weight)
    assert head.generate(net, layer, qs, 4, lambda: None, ()) == decode(net, qs, 4, lambda: None)
    optimizer = optim.AdamW(learning_rate=0.003, bias_correction=True)
    optimizer.init(layer.trainable_parameters())
    step = make_step(layer, optimizer, lambda m, *args: head.loss(m, net.embedding, *args))
    for j in range(3):
        value, norm = step(mx.array(study.rate(j + 1)), *cache)
        mx.eval(value, norm, layer.parameters(), optimizer.state)
        assert np.isfinite(value.item()) and norm.item() > 0
    np.testing.assert_array_equal(original, np.array(net.embedding.weight))
    path = tmp_path / 'adapter.safetensors'
    layer.save_weights(str(path))
    reloaded = head.Readout(persistent, dim=16, width=8)
    reloaded.load_weights(str(path))
    assert set(mx.load(str(path))) == {'left', 'right'}
    responses = head.generate(net, reloaded, qs, 4, lambda: None, ())
    for prompt, tokens in zip(qs, responses, strict=True):
        q = net.embedding(mx.array([prompt])).mean(axis=1)
        for t, token in enumerate(tokens):
            states = net.embedding(mx.array([prompt + tokens[:t]]))
            for block in net.blocks:
                states = block(states)
            logits = net.embedding.as_linear(layer(net.norm(states[:, -1]), q))
            assert mx.argmax(logits).item() == token


def test_status_preserves_readout_fit_and_stage():
    from tools import cycle_health

    reader = cycle_health.reader(study.ROOT / '.agents/skills/read-training-status/scripts/status.py')
    assert reader.planned_updates(dict(module=study.__name__, recipe=study.RECIPE)) == 3072
    state = dict(phase='readout')
    reader.learning_progress(state, dict(arm='local-a1', step=300))
    assert state['training_tags']['arm'] == 'local-a1'
    reader.learning_progress(state, dict(arm='start', stage='probe', completed=8, total=768))
    assert state['evaluation_tags']['arm'] == 'unknown'
