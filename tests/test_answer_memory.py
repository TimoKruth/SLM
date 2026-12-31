import numpy as np
import pytest

from fastcycle import answer_memory as head
from fastcycle import study_memory as study


def test_rejection_minimum_lead_and_tie():
    win, take = head.decide(np.array([[0.5, 0.25], [0.5, 0.26], [0.49, 0.0], [0.6, 0.6], [0.2, 0.9]]))
    assert win.tolist() == [0, 0, 0, 0, 1]
    assert take.tolist() == [True, False, False, False, True]
    with pytest.raises(ValueError):
        head.decide(np.array([[np.nan, 0.5]]))


def test_train_only_statistics_and_optimality():
    train = ['word A', 'wOrd B', 'word a', 'word b']
    h = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=np.float32)
    y = np.array([0, 1, 0, 1])
    fit = head.fit(train, h, y, 2)
    assert list(fit['vocab']) == ['a', 'b', 'word']
    head.verify(train, h, y, 2, fit)
    a = head.predict(['word A'], h[:1], fit)
    b = head.predict(['word a new', 'unseen'], h[:2], fit)
    for name in head.ARMS:
        np.testing.assert_allclose(a[name][0], b[name][0])
        assert np.isfinite(b[name]).all()
    fit['words'][0] += 1
    with pytest.raises(ValueError, match='ridge solution'):
        head.verify(train, h, y, 2, fit)


def test_empty_and_constant_features():
    assert not head.unit(np.ones((2, 2)), np.ones(2)).any()
    assert head.counts(['not present'], ['train']).tolist() == [[0.0]]


def test_relation_edits_change_only_predicate():
    q = study.edit(dict(kind='author', questions=['Who wrote A Great Book?']))
    assert q == study.data.HEADERS[0] + 'Who directed A Great Book?'


def test_pairing_uses_ownership_not_results():
    rows = [dict(kind='author', answer=str(i)) for i in range(192)]
    values = np.zeros((990, 96))
    for j in range(10):
        values[96 * j : 96 * (j + 1)] = np.eye(96)
    scores = {fold: {k: values.copy() for k in head.ARMS} for fold in 'ab'}
    scores['a']['words'][576:586] *= 0.1
    result = study.summarize(rows, scores)
    assert result['arms']['words']['taught']['joint'] == dict(accepted=182, correct=182, forced=192)
    assert result['arms']['words']['omitted']['joint'] == dict(accepted=192, correct=0, forced=0)
    assert result['arms']['combined']['relation']['reused'] == 192
    assert result['promising'] is False
    for fold, start in [('a', 96), ('b', 0)]:
        scores[fold]['combined'][576 + start : 576 + start + 96] = 0
        scores[fold]['combined'][768:960] = 0
    assert study.summarize(rows, scores)['promising'] is True


def test_encoding_does_not_pool_padding_or_mix_rows():
    from types import SimpleNamespace

    import mlx.core as mx

    class Tiny:
        def eval(self):
            pass

        def features(self, ids):
            return mx.stack([ids, ids + 7], axis=-1).astype(mx.float32)

    tok = SimpleNamespace(encode=lambda q: SimpleNamespace(ids=[int(x) for x in q]))
    calls = []
    x = head.encode(Tiny(), tok, ['1', '13'], lambda: None, lambda *args: calls.append(args))
    np.testing.assert_array_equal(x, [[1, 8], [2, 9]])
    assert calls == [(2, 2)]
    with pytest.raises(ValueError, match='Invalid memory prompt'):
        head.encode(Tiny(), tok, ['0'], lambda: None, lambda *args: None)
