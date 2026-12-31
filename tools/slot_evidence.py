"""Recompute the two logged selector probabilities from saved FP32 projections on CPU."""

import json
import math
import stat

import numpy as np

from .overnight_evidence import require


def rows(path, key, shape, indices):
    """Read only the requested rows after validating the tensor offsets against file size."""
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode), 'Expected regular tensor file')
    with path.open('rb') as f:
        size = int.from_bytes(f.read(8), 'little')
        require(0 < size <= min(2**20, info.st_size - 8), 'Invalid tensor header length')
        h = json.loads(f.read(size))
        spec = h.get(key)
        require(
            isinstance(spec, dict) and spec.get('dtype') == 'F32' and spec.get('shape') == list(shape),
            'Unexpected tensor',
        )
        begin, end = spec['data_offsets']
        require(
            type(begin) is int
            and type(end) is int
            and 0 <= begin < end <= info.st_size - 8 - size
            and end - begin == 4 * math.prod(shape)
            and begin % 4 == 0,
            'Bad tensor span',
        )
        data = []
        for i in indices:
            require(type(i) is int and 0 <= i < shape[0], 'Invalid marker index')
            f.seek(8 + size + begin + i * 4 * shape[1])
            data.append(np.frombuffer(f.read(4 * shape[1]), dtype='<f4', count=shape[1]))
    array = np.array(data, dtype=np.float64)
    require(np.isfinite(array).all(), 'Invalid FP32 values')
    return array


def probabilities(markers, gate, scaled):
    z = markers / np.sqrt((markers**2).mean(axis=-1, keepdims=True) + 1e-6)
    x = z @ gate
    if scaled:
        x /= math.sqrt(gate.shape[0])
    exp = np.exp(x - x.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def check(run, study, data):
    from benchmark_eval.storage import sha
    from fastcycle import gap
    from fastcycle.study_joint import parent
    from slm.artifacts import load_tokenizer

    model = parent()
    plan = json.loads((run / 'plan.json').read_bytes())
    require(
        sha(run / 'plan.json') == data['plan_sha256']
        and sha(gap.WEIGHTS) == plan['inputs'][str(gap.WEIGHTS)] == gap.BASE
        and sha(model.tokenizer) == plan['inputs'][str(model.tokenizer)],
        'Changed marker source',
    )
    tok = load_tokenizer(model)
    markers = []
    for text in ('A', 'B'):
        ids = tok.encode(text).ids
        require(ids and 0 not in ids, 'Bad marker')
        markers.append(rows(gap.WEIGHTS, 'backbone.embedding.weight', (16384, 768), ids).mean(axis=0))
    markers = np.stack(markers)
    groups = data['sets'].values() if study == 'position' else (data,)
    fits = 0
    for group in groups:
        for name, fit in group['training'].items():
            require(name.isascii() and name.replace('-', '').isalnum(), 'Unsafe arm')
            folder = run / name
            path = folder / 'adapter.safetensors'
            require(
                not folder.is_symlink() and not path.is_symlink() and sha(path) == fit['weights'],
                'Changed selector weights',
            )
            if name.startswith('uniform-'):
                require(study == 'authors', 'Unexpected constant arm')
                expected = np.full((2, 2), 0.5)
            else:
                gate = rows(path, 'gate', (768, 2), range(768))
                scaled = study != 'authors' and not name.startswith('ordinary-')
                expected = probabilities(markers, gate, scaled)
            observed = np.asarray(fit['gates'])
            require(
                observed.shape == (2, 2)
                and np.allclose(expected, observed, rtol=0, atol=1e-5)
                and np.array_equal(expected >= 0.9, observed >= 0.9),
                'Saved gate disagrees with marker projection',
            )
            fits += 1
    print(f'Verified marker probabilities for {fits} saved readouts')
