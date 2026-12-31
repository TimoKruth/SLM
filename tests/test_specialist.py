import numpy as np
import pytest

from fastcycle import specialist, study_specialists


def test_reversal_and_clipping():
    for k in [2, 3]:
        x = np.arange(k, dtype=float) * 100
        strong = np.zeros((2, k))
        strong[:, 0] = 0.71
        assert specialist.decide(strong, x) == dict(control=0, specialist=k - 1, combined=0)
        strong[:, 0] = 0.3
        assert specialist.decide(strong, x) == dict(control=0, specialist=k - 1, combined=k - 1)
        assert specialist.decide(strong, x + 1000) == specialist.decide(strong, x)
        assert specialist.decide(strong[:, ::-1], x[::-1]) == dict(control=k - 1, specialist=0, combined=0)
    for n in [1, 4, 8]:
        with pytest.raises(ValueError):
            specialist.decide(np.zeros((2, n)), np.zeros(n))
    with pytest.raises(ValueError):
        specialist.decide(np.zeros((2, 2)), [np.nan, 0])


def test_macro_and_item_scores_use_their_own_denominators():
    correct = dict(control=0, combined=1, specialist=0)
    rows = [('a', 2, 1, correct)] * 4 + [('b', 2, 0, correct)]
    summary = study_specialists.summarize(rows)
    assert summary['macro_pp'] == 0
    assert summary['paired']['combined']['delta_pp'] == 60
    assert summary['correct'] == dict(control=1, specialist=1, combined=4)
    assert summary['changed'] == dict(combined=5, specialist=0)


def test_weight_file_rejects_nonfinite_and_wrong_layout(tmp_path):
    path = tmp_path / 'head.npy'
    for weights in [
        np.zeros(1),
        np.full(specialist.WIDTH, np.nan),
        np.ones(specialist.WIDTH, dtype=np.float32),
    ]:
        np.save(path, weights, allow_pickle=False)
        with pytest.raises(ValueError):
            specialist.load(path)
