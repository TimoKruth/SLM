"""Small CPU checks of the development-only intervention policies."""

import numpy as np
import pytest

from fastcycle import study_ablation as study
from fastcycle.ablation_worker import configure


def test_matched_schedule_and_interventions():
    for i, seed in enumerate(study.SEEDS, 1):
        for kind in study.COMPARISONS:
            name = kind + str(i)
            assert study.seed_for(name) == seed
            assert study.rate(name, 100) == (2e-6 if kind == 'slow' else 8e-6)
            for step in (1, 100, 900, 1800):
                assert study.rate(name, step) == study.previous.rate(step) * (0.25 if kind == 'slow' else 1)
    with pytest.raises(ValueError):
        study.rate('margin1', 1)
    with pytest.raises(ValueError):
        study.rate('ce1', 1801)


@pytest.mark.parametrize('freeze', [True, False])
def test_actual_optimizer_respects_freeze_and_plain_ce(freeze):
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    from fastcycle.joint_model import OBJECTIVES, JointModel
    from fastcycle.joint_worker import make_step
    from slm.model import ModelConfig

    model = JointModel(ModelConfig(vocab_size=16, dim=16, heads=2, layers=12, hidden=24), 4)
    count = configure(model, freeze)
    before = {k: np.array(v) for k, v in tree_flatten(model.parameters())}
    assert count == sum(v.size for k, v in before.items() if not (freeze and k.startswith(study.FROZEN)))
    opt = optim.AdamW(learning_rate=8e-6, betas=[0.9, 0.95], weight_decay=0.1, bias_correction=True)
    opt.init(model.trainable_parameters())
    ids = mx.array([[1, 2, 3, 4, 5, 6, 0], [1, 2, 3, 4, 8, 7, 0]])
    labels = mx.array([[0, 3, 5, -1], [1, 3, 5, -1]])
    logits = np.array(model.rank(ids, labels[:, 1:]))[:, :2]
    diff = logits[[0, 1], [1, 0]] - logits[[0, 1], [0, 1]]
    step = make_step(model, opt, OBJECTIVES['option'])
    loss, norm = step(mx.array(8e-6), ids, labels)
    mx.eval(loss, norm, model.parameters(), opt.state)
    assert abs(loss.item() - np.logaddexp(0, diff).mean()) < 1e-5
    after = dict(tree_flatten(model.parameters()))
    changed = {k for k, v in before.items() if not np.array_equal(v, np.array(after[k]))}
    assert 'backbone.blocks.8.down.weight' in changed
    assert 'option.weight' in changed
    assert ('backbone.embedding.weight' in changed) == (not freeze)
    assert ('backbone.blocks.7.down.weight' in changed) == (not freeze)
    if freeze:
        assert not any(k.startswith(study.FROZEN) for k in changed)


def test_promotion_screen_requires_choice_and_span_retention():
    def row(total, choice, span):
        return dict(correct=total, by_route=dict(option=dict(correct=choice), span=dict(correct=span)))

    base = row(30, 10, 9)
    assert study.retained(row(31, 10, 9), base)
    assert not study.retained(row(30, 11, 10), base)
    assert not study.retained(row(32, 9, 10), base)
    assert not study.retained(row(32, 11, 8), base)


def test_endpoint_audit_rejects_changed_frozen_tensor(tmp_path, monkeypatch):
    import mlx.core as mx

    initial = tmp_path / 'initial.safetensors'
    final = tmp_path / 'final.safetensors'
    monkeypatch.setattr(study.gap, 'WEIGHTS', initial)

    def save(path, embedding, upper):
        mx.save_safetensors(
            str(path),
            {
                'backbone.embedding.weight': mx.array([embedding], dtype=mx.float32),
                'backbone.blocks.8.down.weight': mx.array([upper, upper], dtype=mx.float32),
            },
        )

    save(initial, 1, 1)
    save(final, 1, 2)
    assert study.check_endpoint(final, True) == 2
    with pytest.raises(ValueError, match='Unexpected updated tensors'):
        study.check_endpoint(final, False)
    save(final, 2, 2)
    assert study.check_endpoint(final, False) == 3
    with pytest.raises(ValueError, match='Unexpected updated tensors'):
        study.check_endpoint(final, True)


def test_paired_decision_requires_matching_counts():
    from tools.ablation_evidence import check_pair
    from tools.screen_report import pairs

    def fake(n):
        return dict(
            **pairs([1] * n, [1] * n), tasks=n, baseline=n, candidate=n, delta_pp=0, interval_pp=[0, 0]
        )

    scores = dict(correct=1021, by_route=dict(option=dict(correct=723), span=dict(correct=141)))
    row = dict(overall=fake(1021), choices=fake(723), retained=False)
    check_pair(row, scores, scores)
    row['retained'] = True
    with pytest.raises(ValueError, match='Retention'):
        check_pair(row, scores, scores)
    row['choices']['control_only'] += 1
    with pytest.raises(ValueError, match='Incomplete pairs'):
        check_pair(row, scores, scores)


def test_published_results_require_both_matched_schedules():
    import json

    from tools.ablation_evidence import check

    data = json.loads((study.REPORTS / 'aggregate.json').read_bytes())
    check(data)
    data['promising']['slow'] = not data['promising']['slow']
    with pytest.raises(ValueError, match='decision drift'):
        check(data)
    data['promising']['slow'] = not data['promising']['slow']
    data['metrics']['frozen2']['training']['by_objective']['span']['examples'] += 1
    with pytest.raises(ValueError, match='Schedule mismatch'):
        check(data)
