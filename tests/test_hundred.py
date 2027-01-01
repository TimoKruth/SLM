from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from fastcycle.hundred_worker import resume
from fastcycle.study_hundred import next_endpoint


def test_stop_first_full_batch():
    class Data:
        rng = np.random.default_rng(42)
        last_batch_source_tokens = {'x': 6}

        def batch(self, n):
            return None, None, np.ones((n, 3)), None

    data = Data()
    state = dict(step=10, tokens=50, source_tokens={'x': 50}, sampler_state=data.rng.bit_generator.state)
    end = next_endpoint(data, state, 59)
    assert end['step'] == 12 and end['tokens'] == 62 and end['source_tokens'] == {'x': 62}
    assert next_endpoint(data, state, 56)['step'] == 11
    with pytest.raises(ValueError):
        next_endpoint(data, state, 50)


def test_restored_compiled_step_matches_uninterrupted(tmp_path):
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    from slm.model import LanguageModel, ModelConfig
    from slm.optimization import make_training_step
    from slm.train import checkpoint

    config = ModelConfig(dim=16, heads=2, layers=2, context=8, vocab_size=16, hidden=32)

    def create():
        return LanguageModel(config), optim.AdamW(
            learning_rate=3e-4, betas=[0.9, 0.95], weight_decay=0.1, bias_correction=True
        )

    data = SimpleNamespace(rng=np.random.default_rng(7))

    def advance(model, opt, step):
        x = mx.array(data.rng.integers(0, 16, (2, 8), dtype=np.int32))
        loss, norm = step(x, x, mx.ones(x.shape), mx.array(0.00023))
        mx.eval(model.parameters(), opt.state, loss, norm)
        return {k: np.array(v) for k, v in tree_flatten([model.parameters(), opt.state])}

    model, opt = create()
    update = make_training_step(model, opt, compiled=True)
    advance(model, opt, update)
    checkpoint(tmp_path, model, opt, data, dict(step=1, tokens=16, source_tokens={'test': 16}))
    expected = advance(model, opt, update)
    new, new_opt = create()
    state, step = resume(new, new_opt, data, tmp_path)
    assert state['step'] == 1 and state['source_tokens'] == Counter(test=16)
    actual = advance(new, new_opt, step)
    assert actual.keys() == expected.keys()
    for key in actual:
        np.testing.assert_array_equal(actual[key], expected[key])
