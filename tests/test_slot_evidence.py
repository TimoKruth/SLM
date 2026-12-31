import json

import numpy as np
import pytest

from tools.slot_evidence import probabilities, rows


def test_fp32_row_selection_and_bounds(tmp_path):
    p = tmp_path / 'head.safetensors'
    a = np.arange(12, dtype='<f4').reshape(4, 3)

    def store(begin=4, end=52, dtype='F32'):
        h = json.dumps(dict(gate=dict(dtype=dtype, data_offsets=[begin, end], shape=[4, 3]))).encode()
        p.write_bytes(len(h).to_bytes(8, 'little') + h + b'xxxx' + a.tobytes())

    store()
    np.testing.assert_array_equal(rows(p, 'gate', (4, 3), [3, 1]), a[[3, 1]])
    for idx in (4, -1, False):
        with pytest.raises(ValueError):
            rows(p, 'gate', (4, 3), [idx])
    for change in (dict(end=53), dict(begin=0), dict(dtype='BF16')):
        store(**change)
        with pytest.raises(ValueError):
            rows(p, 'gate', (4, 3), [0])
    link = tmp_path / 'other'
    link.symlink_to(p)
    with pytest.raises(ValueError):
        rows(link, 'gate', (4, 3), [0])
    a[3, 0] = np.inf
    store()
    with pytest.raises(ValueError):
        rows(p, 'gate', (4, 3), [3])


def test_selectors_use_the_registered_denominator_and_stable_softmax():
    m = np.eye(2)
    a = probabilities(m, m, False)
    b = probabilities(m, m, True)
    assert a[0, 0] > b[0, 0] > 0.5
    np.testing.assert_allclose(b[1, 1], 1 / (1 + np.exp(-1)), atol=1e-6)
    np.testing.assert_array_equal(probabilities(m, m * 1000, True), m)
