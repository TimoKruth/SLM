"""Numerical and audit checks for bounded offline inference."""

from types import SimpleNamespace

import pytest

from fastcycle.packed import WINDOW, active_decode, packed
from fastcycle.study_packed import validated


def test_cache_shrinks_with_unequal_lengths_and_staggered_stops():
    import mlx.core as mx

    from fastcycle.decoding import decode
    from slm.model import LanguageModel, ModelConfig

    mx.random.seed(6583)
    model = LanguageModel(ModelConfig(vocab_size=32, dim=32, heads=2, layers=3, hidden=48))
    prompts = [[3, 5], [2, 3, 7, 9], [4, 8, 1], [1], [2, 3, 7, 9], [3, 5, 7, 8, 9, 10]]
    plain = decode(model, prompts, 16, lambda: None)
    stops = {plain[1][0], plain[-1][3]}
    expected = decode(model, prompts, 16, lambda: None, stops)
    assert 0 < sum(bool(row) for row in expected) < len(prompts)
    assert active_decode(model, prompts, 16, lambda: None, stops) == expected
    assert active_decode(model, prompts, 16, lambda: None, set(range(32))) == [[] for _ in prompts]
    with pytest.raises(ValueError):
        active_decode(model, [[1] * 1024], 1, lambda: None, set())


def test_decreasing_active_rows_preserve_logits_and_original_slots():
    import mlx.core as mx

    from fastcycle.decoding import decode
    from slm.model import LanguageModel, ModelConfig

    mx.random.seed(713)
    model = LanguageModel(ModelConfig(vocab_size=32, dim=32, heads=2, layers=2, hidden=48))
    prompts = [[4, 7], [1, 8, 3, 2], [5], [1, 2, 3, 4, 5]]
    original = model.embedding.as_linear
    calls = []

    def controlled(x):
        j = len(calls)
        calls.append(len(x))
        # Force three different end times. The fourth row uses ordinary logits.
        values = original(x)
        if j < 3:
            return mx.where(
                (mx.arange(len(x)) == 0)[:, None], mx.where(mx.arange(32) == 31, 100.0, 0.0), values
            )
        return values

    model.embedding.as_linear = controlled
    output = active_decode(model, prompts, 6, lambda: None, {31})
    assert calls[:3] == [4, 3, 2]
    assert list(map(len, output[:3])) == [0, 1, 2]
    model.embedding.as_linear = original
    assert output[-1] == decode(model, prompts, 6, lambda: None, {31})[-1]


@pytest.mark.parametrize('release', [False, True])
def test_window_matches_small_batches_and_honors_guard(release):
    from fastcycle.joint_batch import batch
    from fastcycle.joint_model import JointModel
    from slm.model import ModelConfig

    class Tok:
        def encode(self, text):
            return SimpleNamespace(
                ids=[5 + ord(c) % 10 for c in text], offsets=[(i, i + 1) for i in range(len(text))]
            )

        def token_to_id(self, text):
            return 0

        def decode(self, ids):
            return ' '.join(map(str, ids))

    questions = [
        'Pick.\nA. green\nB. red',
        'Answer the question using the passage.\n\nPassage: A tree.\n\nQuestion: What?',
        'First',
        'Second?',
    ] * 5
    tok = Tok()
    model = JointModel(ModelConfig(vocab_size=16, dim=16, heads=2, layers=2, hidden=32), 1)
    actual = packed(model, tok, questions, lambda: None, 8, release=release)
    original = []
    for i in range(0, len(questions), 8):
        original.extend(batch(model, tok, questions[i : i + 8], lambda: None, 8))
    assert actual == original

    def stopped():
        raise TimeoutError

    with pytest.raises(TimeoutError):
        packed(model, tok, questions, stopped)
    with pytest.raises(ValueError):
        packed(model, tok, ['q'] * (WINDOW + 1), lambda: None)


def test_packed_audit_detects_changed_stop_missing_or_reordered_windows():
    ref = dict(generated='a', method='causal', generated_tokens=1, stop_reason='special_token')
    row = dict(text='a', method='causal', tokens=1, limited=False)
    first = dict(schedule='arrival', offset=0, seconds=1.1, outputs=[row] * WINDOW)
    last = dict(schedule='arrival', offset=WINDOW, seconds=0.1, outputs=[dict(row, limited=True)])
    expected = [ref] * (WINDOW + 1)
    seconds, drift = validated([first, last], 'arrival', expected)
    assert seconds == pytest.approx(1.2) and drift == {'causal': 1}
    for rows in ([last, first], [first], [first, last, last], [first, dict(last, schedule='release')]):
        with pytest.raises(ValueError):
            validated(rows, 'arrival', expected)
