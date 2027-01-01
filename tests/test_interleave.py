from collections import Counter

import numpy as np
import pytest

from fastcycle import interleave_data as data
from fastcycle import study_interleave as study


def test_identical_exposures_and_loss_masking():
    n = data.SIZE
    mask = np.tile([0, 0, 1, 1, 0], (n * 2 + data.EXTRA, 1))
    control = data.supervision(mask, False)
    mixed = data.supervision(mask, True)
    np.testing.assert_array_equal(mixed, mask)
    np.testing.assert_array_equal(control[: 2 * n], mask[: 2 * n])
    assert not control[2 * n :].any()
    for seed in data.SEEDS:
        batches = np.array(list(data.schedule(seed)))
        assert batches.shape == (768, 8)
        assert Counter(batches[:, :4].ravel()) == dict.fromkeys(range(2 * n), 16)
        assert sorted(batches[:, 4:].ravel()) == list(range(n * 2, len(mask)))
        pos, _, w = data.base.targets(mask[batches[0]], control[batches[0]], False)
        assert len(pos[w > 0]) == 8 and (pos[w > 0] < 16).all()


def test_exchanging_one_wrong_answer_for_another_cannot_pass(monkeypatch):
    monkeypatch.setattr(data, 'SIZE', 1)
    monkeypatch.setattr(data, 'EXTRA', 1)
    monkeypatch.setattr(data, 'DEV', 1)
    training = [['a', 'alpha'], ['b', 'alpha'], ['c', 'beta']]
    labels = ['alpha'] * 3 + ['gamma']
    journals = {n: [dict(text='alpha', tokens=1) for _ in labels] for n in ['parent', *study.ARMS]}
    for name in study.ARMS:
        if name.startswith('mixed'):
            journals[name][-1]['text'] = 'BETA.'
    result = study.summarize(journals, labels, training)
    assert result['collisions']['net_by_seed'] == [0, 0, 0]
    assert not result['advance']
    labels[-1] = 'BETA'
    with pytest.raises(ValueError, match='Answer overlap'):
        study.summarize(journals, labels, training)


def test_public_receipts_reject_a_changed_decision():
    import json

    from tools import clues_evidence, interleave_evidence

    for verifier in (clues_evidence, interleave_evidence):
        receipt = json.loads((verifier.FOLDER / 'preparation.json').read_bytes())
        aggregate = json.loads((verifier.FOLDER / 'aggregate.json').read_bytes())
        verifier.check(receipt, aggregate)
        aggregate['advance'] = not aggregate['advance']
        with pytest.raises(ValueError, match='Decision drift'):
            verifier.check(receipt, aggregate)
