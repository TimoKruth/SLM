from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from benchmark_eval.storage import sha, write
from fastcycle import blank_worker as worker
from fastcycle import study_blank as study
from fastcycle.options import Encoded


@pytest.mark.parametrize('count', [1, 2, 4, 8])
def test_gradient_matches_masked_numpy(count):
    rng = np.random.default_rng(42)
    valid = np.arange(8)[None, :] < np.repeat([4 + i % 5 for i in range(count)], 2)[:, None]
    values = np.where(valid, rng.normal(size=valid.shape), -1e9)
    targets = np.tile([1, -1], count)
    exp = np.exp(values)
    prob = exp / exp.sum(axis=1, keepdims=True)
    uniform = valid / valid.sum(axis=1, keepdims=True)
    grad = prob.copy()
    grad[::2, 1] -= 1
    grad[1::2] = 0.5 * (grad[1::2] - uniform[1::2])
    expected = -np.log(prob[::2, 1]).mean() + 0.5 * np.mean(
        (uniform[1::2] * np.log(np.maximum(uniform[1::2], 1e-30) / np.maximum(prob[1::2], 1e-30))).sum(axis=1)
    )
    args = mx.array(values, dtype=mx.float32), mx.array(targets), mx.array(valid)
    assert worker.blank_loss(*args).item() == pytest.approx(expected, abs=1e-6)
    for fn in (mx.grad(worker.blank_loss), mx.compile(mx.grad(worker.blank_loss))):
        np.testing.assert_allclose(np.array(fn(*args)), grad / count, atol=1e-6)


def test_same_order_no_blank_label():
    item = Encoded([7, 8, 9], [[1], [2, 3], [4], [5]])
    buckets = {('a', 128): [(item, 2)]}
    _, ids, labels = worker.paired(buckets, np.random.default_rng(6), [7, 9])
    for i in range(0, len(ids), 2):
        np.testing.assert_array_equal(ids[i, 3:], ids[i + 1, 2:-1])
        assert ids[i + 1, :2].tolist() == [7, 9] and labels[i + 1, 0] == -1
        assert labels[i, 0] == 2 and ids[i, labels[i, 3]] == ids[i + 1, labels[i + 1, 3]] == 4
        assert (labels[i, 1:5] == labels[i + 1, 1:5] + 1).all()
        assert (labels[i : i + 2, 5:] == -1).all()


def test_selection_rechecks_stems_after_preflight():
    table = {'race': dict(counts={'eligible_rows': 2}, rows=2, groups=2, upper=2)}
    rows = [('race', 'g1', 'a', 0, 'same'), ('race', 'g2', 'b', 1, 'same')]
    with pytest.raises(ValueError, match='Insufficient independent panel'):
        study.select(rows, table, quota=2, minimum=2, min_sources=1)
    with pytest.raises(ValueError, match='At most'):
        study.select(rows, table, quota=2, minimum=3, min_sources=1)


def test_control_masks_question_and_seals_both_orders(tmp_path):
    class Tok:
        def encode(self, text):
            assert 'private question' not in text
            return SimpleNamespace(ids=[1, 2] if text.startswith('<bos>') else [ord(text[0]), 2])

    class Model:
        def eval(self):
            pass

        def train(self):
            pass

        def rank(self, x, ends):
            return mx.take_along_axis(x, mx.maximum(ends - 1, 0), axis=1)

    p = 'private question\nA. a\nB. b\nC. c\nD. d'
    h = worker.control(SimpleNamespace(model=Model()), '98m-start', tmp_path, Tok(), [p], lambda: None)
    scores = np.load(tmp_path / '98m-start-empty.npy')
    assert scores[0, :, :4].tolist() == [[97, 98, 99, 100]] * 2
    assert np.isnan(scores[:, :, 4:]).all()
    write(tmp_path / 'requests.json', [p])
    write(tmp_path / 'labels.json', [['race', 3]])
    keys = ['98m-start', '351m-start', '98m-end', '351m-end']
    for k in keys:
        np.save(tmp_path / (k + '.npy'), scores)
        np.save(tmp_path / (k + '-empty.npy'), scores)
    write(
        tmp_path / 'locked.json',
        dict(plan='abc', journals=dict.fromkeys(keys, h), controls=dict.fromkeys(keys, h)),
    )
    result = study.score(tmp_path, 'abc')
    assert result['98m']['empty']['start']['correct'] == 1
    assert sha(tmp_path / '351m-end.npy') == h
    (tmp_path / '351m-end-empty.npy').write_bytes(b'changed')
    with pytest.raises(ValueError, match='Changed control'):
        study.score(tmp_path, 'abc')


def test_public_controls_and_parent_counters():
    from tools.blank_evidence import PRIOR, ROOT, check
    from tools.screen_report import read

    receipt = read(ROOT / 'preparation.json')
    prior = read(PRIOR / 'aggregate.json')
    check(receipt, read(ROOT / 'aggregate.json'), prior)
    for path in [
        ('tracks', '351m', 'cumulative_step'),
        ('tracks', '351m', 'cumulative_tokens'),
        ('scores', '98m', 'empty', 'start', 'confidence'),
        ('scores', '351m', 'empty', 'end', 'correct'),
        ('advance', '98m'),
    ]:
        result = read(ROOT / 'aggregate.json')
        table = result
        for key in path[:-1]:
            table = table[key]
        table[path[-1]] += 1
        with pytest.raises(ValueError):
            check(receipt, result, prior)
