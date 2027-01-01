from contextlib import nullcontext

import mlx.core as mx
import numpy as np
import pytest

from fastcycle import study_tandem as study
from fastcycle import tandem_data as data
from fastcycle import tandem_worker as worker
from fastcycle.options import Encoded
from tools.screen_report import read


def test_fair_time_not_equal_steps():
    ledger = {'98m': 0.0, '351m': 0.0}
    steps = dict.fromkeys(ledger, 0)
    while name := study.next_track(ledger, 10):
        ledger[name] += {'98m': 0.1, '351m': 0.42}[name]
        steps[name] += 1
        assert abs(ledger['98m'] - ledger['351m']) <= 0.421
    assert min(ledger.values()) >= 10
    assert steps['98m'] > 3 * steps['351m']
    with pytest.raises(ValueError):
        study.next_track({'98m': float('nan'), '351m': 0}, 10)


def test_restored_labels_and_reversed_views():
    item = Encoded([7, 9], [[1], [2], [3], [4]])
    _, x, y = data.choices({('qasc', 128): [(item, 2)]}, np.random.default_rng(42))
    for i in range(0, len(y), 2):
        np.testing.assert_array_equal(x[i, 2:6], x[i + 1, 2:6][::-1])
    for row, label in zip(x, y, strict=True):
        assert label[0] == 2 and row[label[3]] == 3 and np.all(label[5:] == -1)


def test_agreement_penalty_and_finite_masked_gradients():
    import mlx.nn as nn

    target = mx.array([0, 0])
    x = mx.array([[2.0, 1.0, -1e9], [2.0, 1.0, -1e9]])
    assert worker.consistency(x, target).item() == pytest.approx(
        nn.losses.cross_entropy(x, target, reduction='mean').item(), abs=1e-6
    )
    x = mx.array([[2.0, 1.0, -1e9], [1.0, 2.0, -1e9]])
    assert worker.consistency(x, target).item() > nn.losses.cross_entropy(x, target, reduction='mean').item()
    assert np.isfinite(np.array(mx.grad(worker.consistency)(x, target))).all()


def test_both_compiled_objectives_with_rolling_restore(tmp_path, monkeypatch):
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    from fastcycle.joint_model import JointModel
    from slm import model
    from slm.train import restore

    class Tiny:
        def __init__(self):
            self.rng = np.random.default_rng(123)

        def batch(self, n):
            x = self.rng.integers(1, 16, size=(n, 8), dtype=np.int32)
            self.last_batch_source_tokens = {'fake': x.size}
            return x, x, np.ones(x.shape, np.float32), np.ones(x.shape, np.float32)

    class Monitor:
        def span(self, name):
            return nullcontext()

    cfg = model.ModelConfig(vocab_size=16, dim=16, heads=2, layers=4, hidden=24)
    net = JointModel(cfg, 4)
    count = sum(v.size for _, v in tree_flatten(net.parameters()))
    monkeypatch.setattr(model, 'ModelConfig', lambda **kw: cfg)
    monkeypatch.setattr(worker, 'sampler', lambda *args: Tiny())
    monkeypatch.setattr(worker.shutil, 'disk_usage', lambda p: type('Disk', (), {'free': 100 * 2**30}))
    monkeypatch.setattr(worker, 'DATA', tmp_path)
    (tmp_path / 'tokenizer.json').write_text('{}')
    monkeypatch.setitem(study.TRACKS, 'tiny', dict(study.TRACKS['351m'], parameters=count, period=2))
    t = worker.Track(
        tmp_path,
        'tiny',
        {('qasc', 128): [(Encoded([5, 6], [[1], [2], [3], [4]]), 2)]},
        dict(plan_sha256='test'),
    )
    for i in range(3):
        t.update(Monitor())
        t.save()
    assert len(list(t.folder.glob('checkpoint-*'))) == 2
    state = read(t.folder / 'checkpoint-0000003/state.json')
    assert state['updates'] == {'choice': 1, 'language': 2}
    opt = optim.AdamW(learning_rate=1e-4)
    restore(t.folder, net, opt, Tiny())
    assert opt.state['step'].item() == 3
    assert all(
        np.array_equal(np.array(v), np.array(dict(tree_flatten(net.parameters()))[k]))
        for k, v in tree_flatten(t.model.parameters())
    )


def test_quarantine_drops_siblings_and_checks_alignment(monkeypatch):
    monkeypatch.setattr(data, 'identity', lambda p: p.split('-')[0])
    monkeypatch.setattr(data, 'body_key', lambda p: 'passage' if p.endswith('1') else None)
    rows = [
        dict(group=g, prompt=p, source='race', split='dev')
        for g, p in [('a', 'x-1'), ('a', 'y-2'), ('b', 'x-3'), ('c', 'z-1'), ('d', 'z-4')]
    ]
    mask = {'race.dev': np.ones(5, dtype=bool)}
    assert study.quarantine([['a', 'x-1']], mask, rows) == {'race': 1}
    assert mask['race.dev'].tolist() == [False] * 4 + [True]
    for invalid in [rows[:-1], [dict(rows[0], split='train')] + rows]:
        with pytest.raises(ValueError):
            study.quarantine([['a', 'x-1']], {'race.dev': np.ones(5, dtype=bool)}, invalid)


def test_time_replay_rejects_reordering_short_runs_and_wrong_exposures():
    from tools.tandem_report import replay

    class Fake:
        def batch(self, name, step):
            return 'language', (), {'test': 6}, 3

    streams = {k: Fake() for k in study.TRACKS}
    rows = [
        dict(
            track=k,
            step=1,
            task='language',
            loss=1,
            norm=2,
            lr=study.rate(k, 0, 0),
            elapsed=1.0,
            seconds=1.0,
            targets=3,
            tokens=6,
        )
        for k in study.TRACKS
    ]
    assert replay(rows, streams, 1)['98m']['source_tokens'] == {'test': 6}
    for bad in [
        rows[::-1],
        rows[:1],
        rows + rows[:1],
        *[
            [dict(rows[0], **{k: v}), rows[1]]
            for k, v in [
                ('lr', 0),
                ('elapsed', 0),
                ('loss', float('nan')),
                ('targets', 2),
                ('tokens', 7),
                ('step', 10),
                ('seconds', 3),
            ]
        ],
    ]:
        with pytest.raises(ValueError):
            replay(bad, streams, 1)


def test_tandem_gates():
    from tools.tandem_report import gates

    scores = {'98m': {'paired': {'interval_pp': [0.01, 2]}}}
    losses = {'98m-start': 1.0, '98m-end': 1.02, '351m-start': 9.0, '351m-end': 6.0}
    assert all(gates(scores, losses).values())
    losses['351m-end'] = 9.0
    losses['98m-end'] = 1.021
    assert not any(gates(scores, losses).values())
    scores['98m']['paired']['interval_pp'][0] = 0
    losses['98m-end'] = 0.99
    assert not gates(scores, losses)['98m']


def test_retire_tandem_blocks_stem_and_group(monkeypatch):
    from fastcycle.retired_tandem import extend

    monkeypatch.setattr(data, 'identity', lambda p: 'stem')
    prior = ({'used'}, set(), set())
    (groups, prompts, _), stems = extend(prior, [['new', 'Question']], 1)
    assert groups == {'new', 'used'} and prompts == {'question'} and stems == {'stem'}
    assert prior[0] == {'used'}
    for rows in [[['used', 'a']], [['new', 'a'], ['new', 'b']], [['new', 'a'], ['b', 'A']]]:
        with pytest.raises(ValueError):
            extend(prior, rows, len(rows))


def test_public_tandem_evidence_rejects_drift():
    from tools.tandem_evidence import ROOT, check

    receipt = read(ROOT / 'preparation.json')
    result = read(ROOT / 'aggregate.json')
    check(receipt, result)
    for path in [
        ('tracks', '351m', 'seconds'),
        ('tracks', '98m', 'tokens'),
        ('scores', '98m', 'paired', 'control_only'),
        ('diagnostics', '98m-start', 'anli', 'answer_tokens'),
        ('advance', '98m'),
    ]:
        copy = read(ROOT / 'aggregate.json')
        table = copy
        for key in path[:-1]:
            table = table[key]
        table[path[-1]] += 1
        with pytest.raises(ValueError):
            check(receipt, copy)
