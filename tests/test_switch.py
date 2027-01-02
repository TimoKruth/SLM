from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from fastcycle import quartets
from fastcycle import study_switch as study
from fastcycle import switch_worker as worker
from fastcycle.options import Encoded


@pytest.mark.parametrize('count', [1, 2, 4])
def test_gradient_matches_both_axes(count):
    scores = np.random.default_rng(42).normal(size=(count, 4, 4))
    exp = np.exp(scores)
    by_answer = exp / exp.sum(axis=2, keepdims=True)
    by_question = exp / exp.sum(axis=1, keepdims=True)
    grad = ((by_answer + by_question) / 2 - np.eye(4)) / (4 * count)
    loss = -np.diagonal(np.log(by_answer * by_question), axis1=1, axis2=2).mean() / 2
    args = (
        mx.array(scores.reshape(-1, 4), dtype=mx.float32),
        mx.array(np.tile(np.arange(4), count), dtype=mx.int32),
    )
    assert worker.matching(*args).item() == pytest.approx(loss, abs=1e-6)
    for fn in (mx.grad(worker.matching), mx.compile(mx.grad(worker.matching))):
        np.testing.assert_allclose(np.array(fn(*args)), grad.reshape(-1, 4), atol=1e-6)


def sample_rows():
    return [
        (
            SimpleNamespace(stem=f'Question {i}', texts=['wrong', f'correct {i}']),
            Encoded([i + 20] * (i + 1), [[99], [i + 1, 9]]),
            1,
        )
        for i in range(4)
    ]


def test_identical_permutation_preserves_target_alignment():
    q = quartets.combine(sample_rows())
    _, ids, labels = quartets.batch({('a', 128): [q]}, np.random.default_rng(7))
    assert labels.shape == (16, 5)
    assert labels[:, 0].tolist() == [0, 1, 2, 3] * 4
    for i in range(0, len(ids), 4):
        for j in range(4):
            assert ids[i + j, j + 1 : j + 9].tolist() == ids[i, 1:9].tolist()
            assert ids[i + j, labels[i + j, j + 1] - 1] == j + 1


@pytest.mark.parametrize('defect', ['copy', 'overlap', 'duplicate', 'stem', 'encoding', 'length'])
def test_reject_ambiguous_or_long_questions(defect):
    rows = sample_rows()
    item, encoding, _ = rows[0]
    if defect == 'copy':
        item.stem = 'Is that CoRRect 3?'
    elif defect == 'overlap':
        item.texts[0] = 'correct 1'
    elif defect == 'duplicate':
        item.texts[1] = 'correct 1'
    elif defect == 'stem':
        item.stem = 'question 1'
    elif defect == 'encoding':
        encoding.options[1] = [2, 9]
    else:
        encoding.prefix = [1] * 505
    assert quartets.combine(rows) is None


def test_alternate_only_on_every_fourth_small_update(monkeypatch):
    s = worker.Stream.__new__(worker.Stream)
    s.order = np.random.default_rng(12)
    s.groups = {('a', 512): [quartets.combine(sample_rows())]}
    monkeypatch.setattr(worker.base.Stream, 'batch', lambda *_: 'base')
    for i in range(12):
        assert s.batch('351m', i) == 'base'
        if i % 4 != 3:
            assert s.batch('98m', i) == 'base'
        else:
            task, (ids, labels), tokens, targets = s.batch('98m', i)
            assert task == 'choice' and tokens['a'] == np.count_nonzero(ids)
            assert labels.shape == (4, 5) and targets == 4


def test_quota_and_stem_uniqueness():
    table = {'race': dict(counts={'eligible_rows': 2}, rows=2, groups=2, upper=2)}
    rows = [('race', 'g1', 'a', 0, 'same'), ('race', 'g2', 'b', 1, 'same')]
    with pytest.raises(ValueError, match='At most'):
        study.select(rows, table)
    with pytest.raises(ValueError, match='Insufficient independent panel'):
        study.select(rows, table, quota=2, minimum=2, min_sources=1)
    with pytest.raises(ValueError, match='Insufficient matching pool'):
        quartets.inventory({('race', 128): [None] * 500})


def test_public_switch_evidence_detects_drift():
    from tools.screen_report import read
    from tools.switch_evidence import PRIOR, ROOT, check

    receipt = read(ROOT / 'preparation.json')
    prior = read(PRIOR / 'aggregate.json')
    check(receipt, read(ROOT / 'aggregate.json'), prior)
    for path in [
        ('matching', 'updates'),
        ('matching', 'questions'),
        ('tracks', '351m', 'cumulative_step'),
        ('scores', '98m', 'empty', 'start', 'correct'),
        ('advance', '351m'),
    ]:
        result = read(ROOT / 'aggregate.json')
        table = result
        for key in path[:-1]:
            table = table[key]
        table[path[-1]] += 1
        with pytest.raises(ValueError):
            check(receipt, result, prior)
    receipt['coverage']['quartets']['race'] = 9999
    with pytest.raises(ValueError, match='Impossible quartet inventory'):
        check(receipt, read(ROOT / 'aggregate.json'), prior)
