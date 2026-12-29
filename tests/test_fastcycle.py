from types import SimpleNamespace

import numpy as np
import pytest

from fastcycle import admission, recognition, run
from fastcycle.recognize_worker import score_batch


def test_causal_batch_matches_independent_full_forward(saved_model):
    import mlx.core as mx
    import mlx.nn as nn

    _, _, model = saved_model
    model.eval()
    examples = [([1, 3, 7], [8, 2]), ([1, 3, 6, 7, 5, 4], [8, 6, 2]), ([1, 6], [4, 2])]
    scores = score_batch(model, examples)
    for (p, t), observed in zip(examples, scores, strict=True):
        logits = nn.log_softmax(model(mx.array([p + t[:-1]])), axis=-1)
        expected = sum(logits[0, len(p) - 1 + j, x].item() for j, x in enumerate(t))
        np.testing.assert_allclose(observed, expected, atol=1e-5)


def test_paired_score_and_control():
    row = dict(key='add-0-00', op='add', style='story', options=[2, 4, 5, 6], operand=2, answer=6)
    result = recognition.analyze([row, row], [[[-3, -4, -5, -1], [-1, -3, -5, -4]]] * 2)
    assert result['conditional/overall']['both'] == result['adjusted/overall']['both'] == 1
    assert result['no_question/overall']['operand'] == 2
    with pytest.raises(ValueError):
        recognition.analyze([row], [[[0] * 4, [0] * 4]])


def test_ollama_requires_empty_stock_server(monkeypatch):
    process = SimpleNamespace(
        exe=lambda: '/Applications/Ollama.app/Contents/Resources/ollama',
        net_connections=lambda _: [SimpleNamespace(status='LISTEN', laddr=('127.0.0.1', 11434))],
        children=lambda: [],
    )
    response = SimpleNamespace(status=200, read=lambda: b'{"models":[]}')
    conn = SimpleNamespace(request=lambda *args: None, getresponse=lambda: response, close=lambda: None)
    monkeypatch.setattr(admission.http.client, 'HTTPConnection', lambda *a, **kw: conn)
    admission.idle_server(process)
    response.read = lambda: b'{"models":[{}]}'
    with pytest.raises(ValueError, match='resident'):
        admission.idle_server(process)
    process.children = lambda: [1]
    with pytest.raises(ValueError, match='runner'):
        admission.idle_server(process)


def test_no_budget_override_or_reuse(tmp_path):
    with pytest.raises(ValueError):
        run.start(recognition, tmp_path, 'bad', 999)
    (tmp_path / 'STOP').touch()
    with pytest.raises(ValueError):
        run.start(recognition, tmp_path, 'bad', 480)
