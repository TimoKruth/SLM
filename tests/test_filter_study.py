import json

import numpy as np
import pytest

from fastcycle import filter_data as f


def test_rebuild_stops_on_reference_drift(tmp_path, monkeypatch):
    # The tiny schedule includes a fact slot that must pass through unchanged.
    seed = f.data.SEEDS[0]
    key = ('language', 'toy', 192)
    rows = [([2, 4, 6], [0, 1, 1], 'group', 'question', '', None)]
    ref = f.data.arrays()
    f.data.write_row(ref, 0, 0, 192, 'language', rows[0][0], rows[0][1], None)
    ref['widths'][1] = 192
    ref['ids'][1, 0] = 77
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(
        json.dumps({'seeds': {str(seed): {'draws': {'language': {'toy': 1}, 'fact': {'triviaqa': 1}}}}})
    )
    monkeypatch.setattr(f.first, 'MANIFEST', manifest)
    monkeypatch.setattr(f.data, 'UPDATES', 2)
    ref = {k: v[:2] for k, v in ref.items()}
    monkeypatch.setattr(f, 'table', lambda name, seed: ref)
    monkeypatch.setattr(f.data, 'draw_slots', lambda *args: [[key], [('fact', 'triviaqa', 192)]])
    records, stats = f.generate({key: rows}, {key: rows}, seed)
    assert all(np.array_equal(records[k], ref[k]) for k in ref)
    assert stats['groups']['language'] == 1
    ref['ids'][0, 0] = 8
    with pytest.raises(ValueError, match='replay reference'):
        f.generate({key: rows}, {key: rows}, seed)


def test_replacement_counts_preserve_multiplicity_and_ignore_order():
    from collections import Counter

    from tools.queue_diagnostic import drift

    assert drift(Counter([1, 1, 2]), Counter([2, 1, 1])) == 0
    assert drift(Counter([1, 1, 2]), Counter([2, 2, 1])) == 1
    assert drift(Counter([1, 1, 1]), Counter([2, 2, 2])) == 3
    with pytest.raises(ValueError, match='Exposure'):
        drift(Counter([1]), Counter([2, 2]))


def test_order_guard_checks_full_batches_and_multiplicity():
    from tools.check_batch_order import verify

    tasks = ['option', 'option', 'option', 'span', 'option']
    a = dict(
        ids=np.array([[1], [1], [2], [3], [4]]),
        labels=np.zeros((5, 2), dtype=np.int32),
        widths=np.ones(5, dtype=np.int32),
    )

    def reorder(indices):
        return {k: v[indices] for k, v in a.items()}

    b = reorder([2, 0, 1, 3, 4])
    assert verify(a, b, tasks, 4) == 2
    b['labels'][0, 0] = 1
    with pytest.raises(ValueError, match='membership'):
        verify(a, b, tasks, 4)
    for indices in ([2, 2, 1, 3, 4], [4, 0, 1, 3, 2], [0, 1, 3, 2, 4]):
        with pytest.raises(ValueError):
            verify(a, reorder(indices), tasks, 4)
