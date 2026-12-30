"""Small public CPU tests for the longer paired campaign."""

from collections import Counter

import numpy as np
import pytest

from fastcycle.long_data import schedule
from fastcycle.long_panel import grams, question
from fastcycle.long_worker import margin_loss
from fastcycle.study_long import ARMS, advantage, rate


def test_each_block_and_pair_are_matched():
    for k in ('1', '2'):
        seed, large = ARMS['large' + k]
        other, small = ARMS['small' + k]
        assert large == 26 and small == 12 and seed == other
        order = schedule(seed, 1800)
        assert order == schedule(other, 1800)
        for i in range(0, 1800, 20):
            assert Counter(order[i : i + 20]) == dict(option=14, span=3, language=3)
    assert schedule(1, 1800) != schedule(2, 1800)
    assert 0 < rate(1) < rate(1800) < rate(100)
    with pytest.raises(ValueError):
        schedule(1, 21)


def test_hard_rival_ignores_padding_and_preserves_gradient():
    import mlx.core as mx
    import mlx.optimizers as optim

    from fastcycle.depth_worker import expand
    from fastcycle.joint_model import JointModel
    from fastcycle.joint_worker import make_step
    from slm.model import ModelConfig

    model = JointModel(ModelConfig(vocab_size=16, dim=16, heads=2, layers=2, hidden=24), 1)
    expand(model, 4)
    ids = mx.array([[1, 2, 3, 4, 5, 6, 0], [1, 2, 3, 4, 8, 7, 0]])
    labels = mx.array([[0, 3, 5, -1], [1, 3, 5, -1]])
    logits = np.array(model.rank(ids, labels[:, 1:]))[:, :2]
    diff = logits[[0, 1], [1, 0]] - logits[[0, 1], [0, 1]]
    expected = np.mean(np.logaddexp(0, diff) + 0.25 * np.maximum(0, 0.5 + diff))
    opt = optim.AdamW(learning_rate=1e-4, bias_correction=True)
    opt.init(model.trainable_parameters())
    step = make_step(model, opt, margin_loss)
    before = np.array(model.backbone.blocks[1].down.weight)
    loss, norm = step(mx.array(1e-4), ids, labels)
    mx.eval(loss, norm, model.parameters(), opt.state)
    assert abs(loss.item() - expected) < 1e-5 and norm.item() > 0
    assert np.any(before != np.array(model.backbone.blocks[1].down.weight))


def test_external_stems_and_question_rendering_ignore_answers():
    row = dict(question='Which?', choices=['one', 'two', 'three', 'four'])
    assert question(dict(row, answer=0)) == question(dict(row, answer=3))
    assert question(dict(row, choices=['A', 'b', 'B', 'c'])) is None
    s = 'one two three four five six seven eight nine ten eleven twelve'
    assert set(grams('Intro: ' + s + '!')) & set(grams(s.upper()))
    assert not list(grams('too short'))


def test_size_claim_needs_both_seeds_and_retained_reading():
    dev = dict(
        metrics={
            k: dict(by_route={'option': dict(correct=8), 'span': dict(correct=4)})
            for k in ('start', 'large1', 'large2')
        }
    )
    test = dict(paired={f'large{i}_vs_small{i}': dict(interval_pp=[0.1, 1]) for i in (1, 2)})
    assert advantage(dev, test)
    test['paired']['large2_vs_small2']['interval_pp'][0] = 0
    assert not advantage(dev, test)
    test['paired']['large2_vs_small2']['interval_pp'][0] = 0.1
    dev['metrics']['large1']['by_route']['span']['correct'] = 3
    assert not advantage(dev, test)
