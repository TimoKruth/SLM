import mlx.core as mx
import pytest

from fastcycle import packed_prefix, shared_prefix
from fastcycle import study_packing as study
from slm.model import LanguageModel, ModelConfig


def toy():
    mx.random.seed(36)
    m = LanguageModel(ModelConfig(vocab_size=32, dim=16, heads=2, layers=2, context=32, hidden=24))
    m.eval()
    m.freeze()
    return m


@pytest.mark.parametrize('group', [1, 2, 4, 8])
def test_matches_independent_rows_and_work_formula(monkeypatch, group):
    m = toy()
    prompts = [[2, 3], [2, 3], [2, 4, 6, 3], [5]]
    heads = {
        'x': lambda z: z,
        'same': lambda z: z,
        'opposite': lambda z: -z,
        'stop': lambda z: mx.zeros_like(z),
        'mix': lambda z: mx.where(mx.arange(4)[:, None] % 2 == 0, 0, z),
    }
    calls = []

    def record(net, ids, pad, prior=()):
        if prior:
            calls.append(ids.shape[0])
        return shared_prefix.forward(net, ids, pad, prior)

    monkeypatch.setattr(packed_prefix, 'forward', record)
    args = (m, heads, prompts, 6, lambda: None, {0})
    expected = shared_prefix.branch(*args)
    assert packed_prefix.branch(*args, group=group) == expected
    counts = study.counts(expected, list(heads), 4, 6, group)
    assert sum(calls) == counts['packed'] <= counts['current']
    assert expected['x'] == expected['same'] and expected['stop'] == [[], [], [], []]
    assert packed_prefix.branch(m, dict(reversed(heads.items())), *args[2:], group=group) == expected


def test_repeated_last_token_cannot_merge_different_histories():
    values = {'a': [[2, 6, 7], [1]], 'b': [[4, 6, 7], [1]]}
    assert study.counts(values, list(values), 2, 3, 2) == dict(current=8, packed=5)


def test_packing_cancellation_limits_and_stops():
    m = toy()
    args = (m, {'x': lambda z: z}, [[1, 2]], 1, lambda: None, {0})
    with pytest.raises(ValueError):
        packed_prefix.branch(*args, group=0)
    with pytest.raises(ValueError):
        packed_prefix.branch(*args[:3], 31, *args[4:])

    def stop():
        raise InterruptedError

    with pytest.raises(InterruptedError):
        packed_prefix.branch(*args[:4], stop, {0})
    assert packed_prefix.branch(*args[:-1], set(range(32))) == {'x': [[]]}


def test_gate_excludes_warmup_and_includes_peak():
    rows = [
        dict(seconds=dict(current=12.0, packed=10.0), peak_bytes=dict(current=1, packed=2)) for _ in range(13)
    ]
    rows[0]['seconds']['current'] = 0.01
    d = study.aggregate(rows)
    assert d['ratio'] == 1.2 and d['recommend'] and d['wins'] == 12
    rows[0]['peak_bytes']['packed'] = 2**31 + 1
    assert not study.aggregate(rows)['recommend']
    assert len({q for i in range(13) for q in study.requests(i)}) == 104
