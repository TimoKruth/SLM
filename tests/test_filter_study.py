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
