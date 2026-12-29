"""Small checks for candidate identity, masking and attribution."""

import numpy as np
import pytest

from fastcycle.options import Encoded, parse_options
from fastcycle.study_options import validate_batches


@pytest.mark.parametrize(
    'prompt,answer,index',
    [
        ('Select.\n\nWhat?\nA. ten\nB. two', 'two', 1),
        ('Explain.\n\nWhich?\nA)ten\nB)two', 'Work.\nAnswer: A)ten', 0),
        ('Choose the correct option, A or B.\n\nWhich? (A) ten (B) two', 'B', 1),
        ('Fill in the blank with the correct option.\n\n_ went.\nOptions: ten; two', 'ten', 0),
        ('Answer yes or no using the passage.\n\nPassage: hi', 'NO', 1),
        (
            'Classify the hypothesis as entailment, neutral, or contradiction.\n\nPremise: a',
            'contradiction',
            2,
        ),
        ('Classify the hypothesis as entailment, or neutral.\n\nPremise: a', 'neutral', 1),
    ],
)
def test_visible_contract(prompt, answer, index):
    contract = parse_options(prompt)
    assert contract.target(answer) == index
    assert contract.target('unrelated') is None


def test_reject_duplicate_and_unordered_options():
    assert parse_options('Choose\nA. x\nB. X') is None
    assert parse_options('Choose\nB. x\nA. y') is None
    assert parse_options('Choose\nA. x') is None


def test_order_maps_to_original_slot():
    item = Encoded([1, 4], [[7, 2], [8, 9, 2]])
    ids, ends = item.ordered([1, 0])
    assert ids == [1, 4, 8, 9, 2, 7, 2] and ends[:2] == [6, 4]
    with pytest.raises(ValueError):
        item.ordered([1, 1])


def test_batch_pair_validation():
    item = Encoded([1, 4], [[7, 2], [8, 9, 2]])
    ids = np.zeros((2, 1, 2048), dtype=np.uint16)
    labels = np.full((2, 1, 16, 9), -1, dtype=np.int32)
    for k in range(2):
        seq, ends = item.ordered([k, 1 - k])
        ids[k].reshape(16, 128)[:, : len(seq)] = seq
        labels[k, 0] = [0, *ends]
    positions, examples = validate_batches(ids, labels, np.array([128]))
    assert positions.tolist() == [112] and examples.tolist() == [16]
    labels[0, 0, 0, 0] = 1
    with pytest.raises(ValueError, match='Targets'):
        validate_batches(ids, labels, np.array([128]))


def test_ranker_padding_and_gradient():
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from fastcycle.option_model import Ranker, loss_fn
    from slm.model import ModelConfig

    model = Ranker(ModelConfig(vocab_size=16, dim=16, heads=2, layers=2, hidden=24), 1)
    ids = mx.array([[1, 4, 7, 2, 8, 2, 0], [1, 4, 8, 2, 7, 9, 2]])
    labels = mx.array([[0, 3, 5, -1], [1, 6, 3, -1]])
    logits = np.asarray(model(ids, labels[:, 1:]))
    assert logits.shape == (2, 3) and np.all(logits[:, 2] < -1e8)
    np.testing.assert_allclose(logits[:1], np.asarray(model(ids[:1, :6], labels[:1, 1:])), atol=2e-5)
    loss, grad = nn.value_and_grad(model, loss_fn)(model, ids, labels)
    assert np.isfinite(loss.item()) and all(np.isfinite(np.asarray(v)).all() for _, v in tree_flatten(grad))


def test_order_aggregation_uses_semantic_slots():
    from fastcycle.option_inference import select

    scores = [[1.0, 3.0], [4.0, 1.0]]
    assert select(scores, 2, 'forward') == 1
    assert select(scores, 2, 'reverse') == 0
    assert select(scores, 2, 'mean') == 0
    with pytest.raises(ValueError):
        select([[float('nan'), 0.0]], 2, 'likelihood')
    with pytest.raises(ValueError):
        select(scores, 3, 'mean')


def test_process_scan_fails_closed(capsys):
    from fastcycle.supervised import inspect_jobs

    def broken():
        raise SystemError('proc_cmdline failure') from PermissionError()

    scans = iter([broken, lambda: [1234]])
    assert inspect_jobs(lambda: next(scans)()) == [1234]
    assert 'Rechecking' in capsys.readouterr().err
    with pytest.raises(SystemError):
        inspect_jobs(broken)

    def other():
        raise SystemError('unrelated')

    with pytest.raises(SystemError, match='unrelated'):
        inspect_jobs(other)


def test_rolling_snapshot(tmp_path):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    from benchmark_eval.storage import sha
    from fastcycle.recovery import snapshot
    from tools.screen_report import read

    model = nn.Linear(3, 2)
    opt = optim.AdamW(learning_rate=1e-4)
    opt.init(model.trainable_parameters())
    for step in (1, 2):
        opt.update(model, {'weight': mx.ones_like(model.weight), 'bias': mx.ones_like(model.bias)})
        snapshot(tmp_path, model, opt, dict(step=step), 'plan')
    path = tmp_path / read(tmp_path / 'recovery.json')['folder']
    state = read(path / 'state.json')
    assert state['last']['step'] == 2 and state['optimizer'] == sha(path / 'optimizer.safetensors')
    assert state['weights'] == sha(path / 'weights.safetensors')
    assert not (tmp_path / 'recovery-0000001').exists()
    assert mx.load(str(path / 'optimizer.safetensors'))['step'].item() == 2
