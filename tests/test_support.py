from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from fastcycle import study_support as study
from fastcycle import support_panel as panel
from fastcycle import support_rank as rank


def test_separate_subjects_and_dedup_before_quota():
    assert len(panel.SUBJECTS) == 12 and not set(panel.SUBJECTS) & set(panel.source.SUBJECTS)
    rows = {
        'a': [(1, 'x', 'stem', {1}), (2, 'y', 'other', {1}), (3, 'z', 'third', {3})],
        'b': [(4, 'w', 'stem', {5}), (5, 'u', 'last', {3}), (6, 'v', 'blocked', {7})],
    }
    items, counts = panel.sample(rows, {6}, 'test', 2)
    assert panel.sample(rows, {6}, 'test', 2) == (items, counts)
    ids = {i for i, _, _ in items}
    assert (
        len(ids) == sum(counts.values())
        and not {1, 2} <= ids
        and not {1, 4} <= ids
        and not {3, 5} <= ids
        and 6 not in ids
    )


def test_retrieval_uses_question_only_stable_ties_and_disjoint_terms():
    docs = [f'common number{j}' for j in range(150)] + ['larch wood ash', 'ash wood larch']
    index = rank.Index(docs + docs)
    assert len(index.docs) == 152 and not index.retrieve({'common'})
    assert [s for _, s in index.retrieve({'larch'})] == [' larch wood ash ', ' ash wood larch ']
    q = SimpleNamespace(stem='Question: larch', texts=['larch', 'wood ash', 'missing', 'ash'])
    a = index.features(q)
    assert not a[0, 4:].any() and a[1, 7] == 1 and a[3, 7] == 0
    q.texts.reverse()
    np.testing.assert_array_equal(index.features(q)[:4], a[:4][::-1])


def design():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 8, rank.N))
    base = rng.normal(size=(80, 8))
    base[:, 4:] = -np.inf
    y = x[:, :4, 0].argmax(axis=1)
    return x, base, y


def test_gradient_and_hessian_with_masked_slots():
    x, b, y = design()
    w = np.arange(rank.N) * 0.01
    _, g, h = rank.objective(x, b, y, w)
    for i, offset in enumerate(np.eye(len(w)) * 1e-5):
        a, ga, _ = rank.objective(x, b, y, w + offset)
        c, gc, _ = rank.objective(x, b, y, w - offset)
        assert (a - c) / 2e-5 == pytest.approx(g[i], abs=1e-7)
        np.testing.assert_allclose((ga - gc) / 2e-5, h[:, i], atol=1e-7)


def test_train_only_scaling_and_predictions_are_order_equivariant():
    x, b, y = design()
    fit, stats = rank.fit(x, b, y, lambda: None, nullcontext)
    assert all(v['gradient'] < 1e-6 for v in stats.values())
    answers = rank.predict(x, b, fit)
    assert set(answers) == set(rank.ARMS)
    assert np.mean(np.array(answers['independent']) == y) > 0.85
    mirrored = rank.predict(x[:, ::-1], b[:, ::-1], fit)
    for k in answers:
        np.testing.assert_array_equal(answers[k], 7 - np.array(mirrored[k]))


def test_no_excess_votes_and_matched_prior_gate():
    s = ['x'] * 20 + ['y'] * 20
    baseline = [1] * 40
    improved = [0] * 40
    choices = dict(control=baseline, prior=baseline, supported=improved, independent=improved)
    assert study.summarize(choices, s, improved)['advance']
    choices['prior'] = improved
    assert not study.summarize(choices, s, improved)['advance']


def test_missing_order_fails_before_unlock(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'unlock', lambda *args: pytest.fail('Read labels before complete journals'))
    (tmp_path / 'results.json').write_text('{}')
    with pytest.raises(KeyError):
        study.report(tmp_path, {}, {})


def test_external_retirement_is_additive_and_rejects_repeated_stems():
    from fastcycle.retired_external import extend

    q = (
        'Choose the correct answer.\n\nQuestion: '
        + ' '.join(str(i) for i in range(14))
        + '\nA. cat\nB. dog\nC. hen\nD. fox'
    )
    previous = {('prior',)}
    result = extend(previous, [q], 1)
    assert result > previous and len(result) == 4 and previous == {('prior',)}
    for rows in ([q, q], [None], [q.replace('Question: ', '')]):
        with pytest.raises(ValueError):
            extend(previous, rows, len(rows))
    with pytest.raises(ValueError):
        extend(result, [q], 1)
