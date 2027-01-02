import json
from types import SimpleNamespace

import numpy as np
import pytest

from benchmark_eval.storage import sha, write
from fastcycle import horizons, passage_data, passage_worker
from fastcycle.options import Encoded


class Tok:
    def encode(self, text):
        return SimpleNamespace(ids=[ord(c) + 1 for c in text])


def sample():
    return [
        ('Read.\n\nPassage: Lime apple olive pear.\nQuestion: Which fruit is number ' + str(i) + '?', a)
        for i, a in enumerate(('Lime', 'apple', 'olive', 'pear'))
    ]


def test_one_passage_four_stems_same_choices():
    rows = sample()
    draw = passage_data.choose({'x': rows}, Tok(), 42)
    assert len(draw) == 1
    group = passage_data.pool(draw, Tok())['squad', 256][0]
    assert len({tuple(q.prefix) for q in group}) == 4
    assert all(q.options == group[0].options for q in group)
    assert passage_data.choose({'x': rows + [rows[0]]}, Tok(), 42) == []


@pytest.mark.parametrize('bad', ['missing', 'copy', 'nested', 'body', 'length', 'repeated'])
def test_bad_quartet(bad):
    rows = sample()
    q, a = rows[0]
    if bad == 'copy':
        q += ' APPLE'
    elif bad == 'nested':
        a = 'apple olive'
    elif bad == 'missing':
        a = 'orange'
    elif bad == 'body':
        q = q.replace('pear', 'guava')
    elif bad == 'repeated':
        q = rows[1][0]
    else:
        q += 'z' * 512
    rows[0] = (q, a)
    assert passage_data.quartet(rows, Tok()) is None


def test_stream_preserves_natural_and_language_batches(monkeypatch):
    s = passage_worker.Stream.__new__(passage_worker.Stream)
    s.order = np.random.default_rng(42)
    s.groups = {('squad', 512): [tuple(Encoded([i + 1], [[1], [2], [3], [4]]) for i in range(4))]}
    monkeypatch.setattr(passage_worker.base.Stream, 'batch', lambda *_: 'natural')
    assert [s.batch('98m', i) for i in range(3)] == ['natural'] * 3
    assert s.batch('351m', 3) == 'natural'
    task, (_, labels), counts, n = s.batch('98m', 3)
    assert task == 'choice' and counts == {'squad': 20} and n == 4
    assert labels[:, 0].tolist() == [0, 1, 2, 3]


def test_blind_crossing_and_tamper(tmp_path):
    p = 'Which?\nA. pear\nB. lime\nC. orange\nD. banana'
    rows = []
    for name in ('98m', '351m'):
        folder = tmp_path / name
        folder.mkdir()
        for i, t in enumerate((5, 10, 11, 20), 1):
            rows.append(dict(track=name, seconds=t, step=i))
            if t not in (10, 20):
                continue
            path = folder / f'blind-{t}.npy'
            scores = np.full((1, 2, 8), np.nan)
            scores[:, :, :4] = [0, 1, 0, 0]
            np.save(path, scores)
            write(path.with_suffix('.json'), dict(at=t, seconds=t, step=i, sha256=sha(path), plan='a'))
    log = tmp_path / 'steps.jsonl'
    log.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    write(tmp_path / 'authorization.json', dict(start=1))
    write(tmp_path / 'locked.json', dict(at=22, plan='a', ledger=sha(log)))
    result = horizons.verify(tmp_path, 'a', [10, 20], [p])
    assert len(result) == 4 and all(v == [1] for v in result.values())
    with pytest.raises(ValueError, match='Missing training horizon'):
        horizons.verify(tmp_path, 'a', [10, 25], [p])
    (tmp_path / '98m/blind-10.npy').write_bytes(b'drift')
    with pytest.raises(ValueError, match='Changed intermediate'):
        horizons.verify(tmp_path, 'a', [10, 20], [p])


def test_probe_once_after_step(monkeypatch):
    track = passage_worker.Track.__new__(passage_worker.Track)
    track.state = dict(seconds=599.75)
    seen = []
    track.probe = seen.append

    def advance(self, monitor):
        self.state['seconds'] += 0.25
        return dict(self.state)

    monkeypatch.setattr(passage_worker.base.Track, 'update', advance)
    track.update(None)
    track.update(None)
    assert seen == [600]


def test_public_passage_audit():
    from tools.passage_evidence import PRIOR, ROOT, check
    from tools.screen_report import read

    receipt = read(ROOT / 'preparation.json')
    prior = read(PRIOR / 'aggregate.json')
    check(receipt, read(ROOT / 'aggregate.json'), prior)
    for path in [
        ('horizons', '351m', '600', 'step'),
        ('horizons', '98m', '1200', 'seconds'),
        ('scores', '98m', 'curve', '600'),
        ('matching', 'questions'),
        ('tracks', '351m', 'cumulative_tokens'),
        ('scores', '98m', 'empty', 'start', 'correct'),
    ]:
        result = read(ROOT / 'aggregate.json')
        table = result
        for key in path[:-1]:
            table = table[key]
        table[path[-1]] = -1
        with pytest.raises(ValueError):
            check(receipt, result, prior)
