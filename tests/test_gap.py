"""Small CPU exercises of the December gap campaign. No real weights or datasets."""

import numpy as np
import pytest

from fastcycle.candidate_model import POLICIES, base_scores, decision, epoch_order, head
from fastcycle.depth_worker import expand
from fastcycle.study_candidates import winner
from fastcycle.worked import checked, trace, verified


def test_new_layers_preserve_both_attention_paths():
    import mlx.core as mx

    from fastcycle.joint_model import JointModel
    from slm.model import ModelConfig

    model = JointModel(ModelConfig(vocab_size=32, dim=16, heads=2, layers=3, hidden=24), 1)
    x = mx.array([[1, 2, 3, 4, 0], [1, 2, 3, 5, 6]])
    before = np.array(model.backbone(x)), np.array(model.features(x))
    expand(model, 6)
    assert model.causal == 5 and len(model.backbone.blocks) == model.backbone.config.layers == 6
    np.testing.assert_array_equal(before[0], np.array(model.backbone(x)))
    np.testing.assert_array_equal(before[1], np.array(model.features(x)))
    with pytest.raises(ValueError):
        expand(model, 3)


def test_verifier_starts_at_control_and_masks_padding():
    import mlx.core as mx

    h = mx.ones((2, 3, 4))
    dual = mx.array([[[1.0, 0.0], [0.0, 0.0], [1.0, 2.0]]] * 2)
    valid = mx.array([[True, True, False], [True, True, True]])
    base = base_scores(np.array(dual), np.array(valid))
    for k in POLICIES[:4]:
        scores = np.array(head(k, 4)(h, dual, valid))
        assert scores[0, 2] == -1e9
        if k in ('verifier', 'curriculum'):
            np.testing.assert_array_equal(scores, base)


def test_gate_and_paired_selection():
    raw = np.array([[1.0, 0.3, 0.2], [1.0, 0.1, 0.0], [1.0, 1.0, 0.0]])
    logits = np.array([[0.0, 2.0, 3.0], [0.0, 1.0, 2.0], [0.0, 0.0, 1.0]])
    assert decision(logits, raw, True).tolist() == [1, 0, 0]
    assert decision(logits, raw, False).tolist() == [2, 2, 2]
    metrics = {name: dict(seeds=[21, 14]) for name in POLICIES}
    metrics['base'] = dict(correct=10)
    assert winner(metrics) == 'base'
    metrics['curriculum']['seeds'] = [16, 16]
    metrics['verifier']['seeds'] = [16, 16]
    assert winner(metrics) == 'verifier'
    metrics['independent']['seeds'] = [15, 20]
    assert winner(metrics) == 'verifier'


def test_curriculum_matches_exposure_and_replays_hard_cases():
    rng = np.random.default_rng(42)
    values = np.array([-2.0, -3.0, 0.0, -4.0])
    assert epoch_order(values, rng, 0, True).tolist() == [3, 1, 0, 2]
    assert list(epoch_order(values, rng, 3, True)).count(2) >= 2
    for i in range(4):
        assert sorted(epoch_order(values, rng, i, False)) == list(range(4))


def test_exact_equations_only():
    assert checked('3/4=0.75') and checked('3--2=5')
    assert not any(map(checked, ['1/0=0', '4*5=19', '2**3=8', '1000000000+1=1000000001', 'abs(1)=1']))
    assert trace('<<3*4=12>> <<12-5=7>>\n#### 7') == '3*4=12\n12-5=7\nFinal answer: 7'
    assert trace('<<3*4=12>>\n#### 8') is None
    assert not verified('2+3=5\nFinal answer: 5\nmore')
