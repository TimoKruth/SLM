"""Small CPU exercises for paired evidence selection. No model or corpus download."""

from types import SimpleNamespace

import numpy as np
import pytest

from fastcycle.grounding_data import candidates, eligible
from fastcycle.grounding_worker import loss_fn, objective, reduction


def test_margin_ignores_fixed_answer_preference():
    import mlx.core as mx

    # AB and BA shift by the same amount when a model always favors A.
    values = mx.array([1.0, 2.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    shift = mx.array([-0.5, 0.5, 0.5, -0.5, 0.0, 0.0, 0.0, 0.0])
    assert objective(values, 0.25).item() == pytest.approx(objective(values + shift, 0.25).item())
    grad = mx.grad(lambda x: objective(x, 0.0))(values)
    assert grad.tolist() == pytest.approx([1 / 6, 1 / 6, 0, 0, 1 / 6, 1 / 6, 1 / 6, 1 / 6])
    grad = mx.grad(lambda x: objective(x, 0.25))(values)
    assert grad[0].item() > 1 / 6 and grad[2].item() < 0


def test_sparse_loss_matches_independent_sequence_losses(saved_model):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    _, _, model = saved_model
    ids = np.array(
        [[1, 3, 7, 4, 8, 2, 0], [1, 3, 6, 4, 7, 5, 2], [1, 3, 7, 4, 7, 5, 2], [1, 3, 6, 4, 8, 2, 0]] * 2,
        dtype=np.int32,
    )
    mask = np.zeros_like(ids)
    mask[:, 4:] = ids[:, 4:] != 0
    idx, labels, reducer = reduction(ids, mask)
    np.testing.assert_allclose(reducer.sum(axis=1), 1)
    args = list(map(mx.array, [ids[:, :-1], idx, labels, reducer]))

    def dense(m):
        nll = nn.losses.cross_entropy(m(args[0]), mx.array(ids[:, 1:]), reduction='none')
        active = mx.array(mask[:, 1:])
        losses = mx.sum(active * nll, axis=1) / active.sum(axis=1)
        return objective(losses, 0.25)

    value, grad = nn.value_and_grad(model, loss_fn)(model, *args, mx.array(0.25))
    expected, reference = nn.value_and_grad(model, dense)(model)
    assert value.item() == pytest.approx(expected.item(), abs=1e-5)
    for (name, a), (other, b) in zip(tree_flatten(grad), tree_flatten(reference), strict=True):
        assert name == other
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=2e-5)


def test_select_distinct_evidence():
    tok = SimpleNamespace(encode=lambda text: SimpleNamespace(ids=text.split()))

    def row(i, q, a):
        return dict(
            original_id=i, prompt='Use the passage.\n\nPassage: One two three.\nQuestion: ' + q, answer=a
        )

    a, b = row(1, 'First?', 'One'), row(2, 'Second?', 'two')
    assert eligible(a) == eligible(b)
    assert not eligible(row(3, 'Third?', 'absent'))
    assert list(candidates([a, b], tok, 128)) == [(a, b)]
    assert not list(candidates([a, row(4, 'Other?', 'One two')], tok, 128))
    assert not list(candidates([a, b, row(5, 'First?', 'three')], tok, 128))


def test_joint_assignment_scores_both_orders_and_ties():
    from fastcycle.study_grounding_eval import assignment

    # Mean scores favor the diagonal, despite larger total losses for the
    # longer alternatives. Changing the key must negate the same margin.
    r = dict(scores=[-4.0, -2.0, -12.0, -1.0], lengths=[4, 1, 4, 1])
    assert assignment(r, 0) == 3
    assert assignment(r, 1) == -3
    assert assignment(dict(r, scores=[-4.0, -2.0, -4.0, -2.0]), 0) == 0
    with pytest.raises(ValueError):
        assignment(dict(r, scores=[0.0, -2.0, np.nan, 1.0]), 0)


def test_paired_generation_remains_separate_from_ranking(monkeypatch):
    from fastcycle import study_grounding_eval as study

    monkeypatch.setattr(study, 'score_inputs', lambda tok, item: [([1], [2])] * 4)
    items = [
        dict(
            prompts=['Passage: red green\nQuestion: first?', 'Passage: red green\nQuestion: last?'],
            options=['green', 'red'],
        )
    ]
    keys = [dict(order=1, source='toy')]
    ranks = [dict(scores=[-1.0, -1.0, -1.0, -1.0], lengths=[1] * 4)]
    answers = [
        dict(generated=' RED ', stop_reason='special_token', first_token_seconds=0.025),
        dict(generated='green', stop_reason='token_limit', first_token_seconds=0.010),
    ]
    result, hits, matches = study.compare_passages(items, keys, answers, ranks, None)
    assert hits == [1, 0] and matches == [0]
    assert result['total']['cutoffs'] == result['total']['ties'] == 1
    assert result['total']['both'] == 0
    answers[1]['stop_reason'] = 'special_token'
    result, hits, matches = study.compare_passages(items, keys, answers, ranks, None)
    assert result['total']['both'] == 1 and matches == [0]
    answers[1]['generated'] = 'red'
    result, _, _ = study.compare_passages(items, keys, answers, ranks, None)
    assert result['total']['same_response'] == result['total']['other_answer'] == 1


def test_stratified_interval_preserves_pair_correlations():
    from fastcycle.study_grounding_eval import interval

    keys = [dict(source='a'), dict(source='b'), dict(source='b')]
    assert interval(keys, [0, 0, 1, 0, 0, 1], [1, 1, 0, 1, 1, 0]) == [33.333, 33.333]
    with pytest.raises(ValueError):
        interval(keys, [0, 0], [1, 1])


def test_audit_rejects_short_generation_or_drift(tmp_path):
    import json

    from benchmark_eval.storage import sha
    from fastcycle.study_grounding_eval import load

    name = 'original-free'
    p = tmp_path / (name + '.jsonl')
    row = dict(
        index=0,
        seconds=0.1,
        generated_tokens=3,
        token_budget=64,
        stop_reason='special_token',
        first_token_seconds=0.01,
    )
    p.write_text(json.dumps(row) + '\n')
    meta = {name: dict(sha256=sha(p), count=1)}
    assert load(tmp_path, 'original', 'free', 1, meta) == [row]
    p.write_text(json.dumps(dict(row, token_budget=32)) + '\n')
    with pytest.raises(ValueError, match='drift'):
        load(tmp_path, 'original', 'free', 1, meta)
    meta[name]['sha256'] = sha(p)
    with pytest.raises(ValueError, match='mismatch'):
        load(tmp_path, 'original', 'free', 1, meta)


def test_joint_match_can_hide_a_preference_for_one_answer():
    from tools.grounding_diagnostic import independent

    row = dict(scores=[-1.0, -5.0, -1.0, -2.0], lengths=[1] * 4)
    result = independent([dict(order=0)], [row])
    assert result['correct'] == result['same_choice'] == result['joint_correct_despite_same_choice'] == 1
    assert result['both'] == result['ties'] == 0
    assert independent([dict(order=1)], [row])['joint_correct'] == 0
