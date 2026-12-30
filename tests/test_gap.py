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


def test_rerank_preserves_original_coordinates():
    from fastcycle.study_gap import close, rerank

    assert close([0.3, 1.0, 0.2])
    assert not close([0.2, 1.0, 0.1])
    assert rerank([[0.3, 1.0, 0.2], [0.3, 1.0, 0.2]], [[2, 1, 3], [2, 1, 3]]) == 0
    with pytest.raises(ValueError):
        rerank([[0.1, 0.3], [0.1, 0.3]], [[1, 2], [float('nan'), 0]])


def test_no_key_access_for_partial_references(tmp_path, monkeypatch):
    from fastcycle import gap_report as module

    monkeypatch.setattr(module, 'SLM', tmp_path)
    outputs = {k: [{}] for k in module.ARMS + list(module.BUDGETS)}
    outputs['qwen4'] = []
    with pytest.raises(ValueError, match='Missing complete passes'):
        module.unlock(outputs, {'draw': {'items': 1}})
    del outputs['qwen4']
    with pytest.raises(ValueError, match='Missing complete passes'):
        module.unlock(outputs, {'draw': {'items': 1}})


def test_paired_reporting_counts_cutoffs_even_with_correct_text():
    from fastcycle.gap_report import ARMS, BUDGETS, compare

    rows = [dict(source='gsm8k', original_id='a', prompt='Compute.', answer='#### 5')]
    result = dict(
        generated='5',
        generated_tokens=1,
        stop_reason='special_token',
        method='causal',
        seconds=0.1,
        first_token_seconds=0.01,
    )
    outputs = {k: [result] for k in ARMS + list(BUDGETS)}
    outputs['qwen38'] = [dict(result, stop_reason='output_limit')]
    outputs['base'] = [dict(result, generated='')]
    data = compare(rows, outputs)
    assert data['metrics']['base']['empty'] == 1
    assert data['metrics']['qwen38']['correct'] == 0
    assert data['metrics']['primary']['correct'] == 1
    assert data['paired']['primary_vs_base']['candidate_only'] == 1
    assert data['paired']['qwen38_vs_primary']['control_only'] == 1


def test_public_development_evidence_detects_changes():
    import json

    from tools.gap_evidence import REPORTS, check_choices, check_depth, check_diagnostic

    def load(name):
        return json.loads((REPORTS / (name + '.json')).read_bytes())

    choices, depth, diagnostic = map(load, ('candidates', 'depth', 'diagnostic'))
    check_choices(choices)
    check_depth(depth)
    check_diagnostic(diagnostic, depth)
    choices['selected'] = 'curriculum_gate'
    with pytest.raises(ValueError, match='option policy'):
        check_choices(choices)
    next(iter(depth['results'].values()))['parameters'] += 1
    with pytest.raises(ValueError, match='model size'):
        check_depth(depth)
    next(iter(diagnostic['checks'].values()))['also_correct'] = 999
    with pytest.raises(ValueError, match='trace totals'):
        check_diagnostic(diagnostic, depth)


def test_public_comparison_requires_every_paired_contrast():
    import json

    from tools.gap_evidence import REPORTS, check_panel

    choices = json.loads((REPORTS / 'candidates.json').read_bytes())
    panel = json.loads((REPORTS / 'panel.json').read_bytes())
    check_panel(panel, choices)
    panel['paired'].pop('primary_vs_base')
    with pytest.raises(ValueError, match='Missing comparison'):
        check_panel(panel, choices)
