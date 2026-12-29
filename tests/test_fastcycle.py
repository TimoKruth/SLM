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


def test_sparse_loss_and_gradient_match_dense(saved_model):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from fastcycle.align_worker import pack_targets, sparse_loss
    from slm.model import loss_fn

    _, _, model = saved_model
    ids = np.array([[1, 4, 5, 7, 8, 2, 0], [1, 3, 4, 6, 2, 0, 0]], dtype=np.int32)
    weights = np.array([[0, 0, 0, 1, 1, 1, 0], [0, 0, 0, 1, 1, 0, 0]], dtype=np.float32)
    x = mx.array(ids[:, :-1])
    dense, grad = nn.value_and_grad(model, loss_fn)(model, x, mx.array(ids[:, 1:]), mx.array(weights[:, 1:]))
    sparse, g = nn.value_and_grad(model, sparse_loss)(model, x, *map(mx.array, pack_targets(ids, weights)))
    np.testing.assert_allclose(sparse.item(), dense.item(), atol=1e-5)
    for (a, ga), (b, gb) in zip(tree_flatten(grad), tree_flatten(g), strict=True):
        assert a == b
        np.testing.assert_allclose(np.array(ga), np.array(gb), atol=1e-5)
    with pytest.raises(ValueError):
        pack_targets(ids, weights * 0)


def test_timed_decoder_matches_frozen_generator(saved_model):
    import time

    from fastcycle.align_worker import greedy_generate
    from slm.inference import greedy_generate as baseline

    _, tok, model = saved_model
    for limit in (1, 9, 64):
        result = greedy_generate(model, tok, 'hello', limit, time.time() + 5)
        assert result.pop('first_token_seconds') >= 0
        expected = baseline(model, tok, 'hello', limit)
        assert expected.pop('cached')
        assert result == expected


def test_compiled_alignment_steps(saved_model, tmp_path, monkeypatch):
    import os
    import time

    from fastcycle import align_worker
    from slm_perf.runtime import Monitor
    from tools.screen_report import read

    folder, _, model = saved_model
    args = SimpleNamespace(config={}, tokenizer=folder / 'tokenizer.json')
    monitor = Monitor(tmp_path / 'trace')
    monkeypatch.setattr(align_worker, 'UPDATES', 2)
    monkeypatch.setattr(align_worker, 'checkpoint', lambda *a: folder / 'config.json')
    data = np.ones((2, 4, 12), dtype=np.uint16)
    data[1, :, :5] = 0
    np.save(tmp_path / 'F.npy', data, allow_pickle=False)
    auth = dict(parent=os.getppid(), deadline=time.time() + 30, end_monotonic=time.monotonic() + 30)
    align_worker.train(model, args, tmp_path, auth, monitor)
    assert monitor.steps == 2
    assert read(tmp_path / 'F/trained.json')['targets'] == 28


def test_rank_padded_options_matches_single_examples(saved_model):
    import mlx.core as mx
    import mlx.nn as nn

    from fastcycle.select_worker import score_batch

    _, _, model = saved_model
    model.eval()
    examples = [([1, 4, 7], [6, 2]), ([1, 4, 7], [6, 4, 7, 8, 7, 5, 2]), ([1, 4, 7], [8, 2])]
    for (p, t), observed in zip(examples, score_batch(model, examples), strict=True):
        logits = nn.log_softmax(model(mx.array([p + t[:-1]])), axis=-1)
        expected = sum(logits[0, len(p) - 1 + j, x].item() for j, x in enumerate(t))
        np.testing.assert_allclose(observed, expected, atol=1e-5)


def test_options_visible_without_key():
    from fastcycle.selection import candidates, choose

    task = dict(source='arc', prompt='Which?\n1. First\n2. Second\n3. Third\n4. Fourth', legacy={})
    assert candidates(task) == ['First', 'Second', 'Third', 'Fourth']
    task.update(reference='Fourth', legacy={'answer': 'Fourth'})
    assert candidates(task) == ['First', 'Second', 'Third', 'Fourth']
    assert choose([-2.0, -3.0], [2, 4], True) == 1
    assert choose([-2.0, -3.0], [2, 4], False) == 0
    assert choose([-2.0, -4.0], [2, 4], True) == 0
    with pytest.raises(ValueError):
        choose([1.0, -2.0], [2, 4], True)
    with pytest.raises(ValueError):
        candidates(dict(task, prompt='Ask\nA. Yes\nB. yes'))


def test_single_phase_refuses_wrong_budget(tmp_path):
    from fastcycle.launch import start

    with pytest.raises(ValueError, match='budget'):
        start(tmp_path, 'fake', 601)


def test_left_padded_decoding(saved_model):
    import mlx.core as mx

    from fastcycle.decoding import decode
    from slm.inference import cached_forward

    _, _, model = saved_model
    model.eval()
    prompts = [[1, 4, 7], [1, 3, 7, 8, 7, 4, 8], [1, 4]]
    expected = []
    for prompt in prompts:
        ids = prompt
        cache = None
        row = []
        for _ in range(16):
            logits, cache = cached_forward(model, mx.array([ids]), cache)
            ids = [int(mx.argmax(logits[0, -1]).item())]
            row.extend(ids)
        expected.append(row)
    assert decode(model, prompts, 16, lambda: None) == expected
    stop = expected[0][0]
    assert decode(model, prompts, 16, lambda: None, {stop}) == [
        r[: r.index(stop)] if stop in r else r for r in expected
    ]
    with pytest.raises(ValueError):
        decode(model, prompts, 64, lambda: None)


def test_batches_separate_sources_skip_ranked_and_cover_remainders(saved_model):
    from fastcycle.batched import groups

    _, tok, _ = saved_model
    tasks = [dict(source='mrpc', prompt='hello ' * i) for i in range(10, 0, -1)]
    tasks.append(dict(source='arc', prompt='pick\nA. Yes\nB. No', legacy={}))
    tasks.append(dict(source='wic', prompt='hello'))
    batches = list(groups(tasks, tok))
    assert [[i for i, _ in batch] for batch in batches] == [[9, 8, 7, 6, 5, 4, 3, 2], [1, 0], [11]]


def test_local_batch_validates_and_restores_order(saved_model):
    import json

    from fastcycle.answer import answer, parse

    _, tok, model = saved_model
    chat = SimpleNamespace(model=model, tokenizer=tok, maximum=4)
    request = parse('[{"prompt":"hello"},{"prompt":"hello","choices":["yes","world"]},{"prompt":"world"}]')
    rows = answer(chat, request, lambda: None)
    assert [r['method'] for r in rows] == ['greedy', 'ranked', 'greedy']
    assert rows[1]['text'] == request[1]['choices']['AB'.index(rows[1]['option'])]
    assert rows[2] == answer(chat, request[2:], lambda: None)[0]
    for bad in [
        [],
        [{'prompt': 'hello', 'answer': 'yes'}],
        [{'prompt': '<question>'}],
        [{'prompt': 'hello', 'choices': ['X', 'x']}],
        [{'prompt': 'hello', 'choices': ['Y', '<eos>']}],
    ]:
        with pytest.raises(ValueError):
            parse(json.dumps(bad))
    with pytest.raises(ValueError, match='context'):
        answer(chat, [dict(prompt='world ' * 75)], lambda: None)
