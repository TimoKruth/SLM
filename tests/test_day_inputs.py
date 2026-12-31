import hashlib
import json

import pytest

from tools import day_inputs as source


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def test_index_matches_checkout_and_known_plan_owners():
    raw = source.INDEX.read_bytes()
    owners = source.check(source.inventory(raw), source.ROOT)
    assert len(owners) == 306
    assert set(owners['uv.lock'].split(',')) == set(source.PLANNED)
    assert set(owners['fastcycle/try_joint.py'].split(',')) == {'capped', 'context', 'interaction', 'support'}
    with pytest.raises(ValueError, match='inventory changed'):
        source.inventory(raw + b' ')


def test_drift_aggregated_without_following_links(tmp_path):
    p = tmp_path / 'slm'
    p.mkdir()
    (p / 'linked.py').symlink_to(tmp_path / 'uv.lock')
    (p / 'extra.py').write_bytes(b'')
    (tmp_path / 'uv.lock').write_bytes(b'a')
    index = {'day': {'uv.lock': sha(b'b'), 'slm/linked.py': sha(b'a'), 'slm/missing.py': sha(b'a')}}
    with pytest.raises(ValueError) as err:
        source.check(index, tmp_path)
    for reason in (
        'uv.lock changed (day)',
        'linked.py missing or linked',
        'missing.py missing or linked',
        'extra.py added',
    ):
        assert reason in str(err.value)


@pytest.mark.parametrize(
    'bad',
    [
        '/tmp/something.py',
        '../uv.lock',
        'slm//a.py',
        'runs/plan.json',
        'data/a.py',
        'reports/../foo.md',
        'tools/data.json',
    ],
)
def test_non_public_paths_rejected(tmp_path, bad):
    with pytest.raises(ValueError, match='Unsafe'):
        source.check({'day': {bad: sha(b'')}}, tmp_path)


def test_local_read_verifies_plans_and_never_opens_private_rows(monkeypatch, tmp_path):
    hashes = {str(tmp_path / name): sha(b'raw') for name in ('runs/secret', 'data/text', 'uv.lock')}
    raw = json.dumps(dict(inputs=hashes)).encode()
    monkeypatch.setattr(source, 'PLANNED', {'day': ('one', sha(raw)), 'memory': ('two', sha(raw))})
    for run in ('one', 'two'):
        p = tmp_path / 'runs' / (run + '-2026-12-31')
        p.mkdir(parents=True)
        (p / 'plan.json').write_bytes(raw)
    assert source.reconstruct(tmp_path) == {'day,memory': {'uv.lock': sha(b'raw')}}
    (p / 'plan.json').write_bytes(b'other')
    with pytest.raises(ValueError, match='memory plan changed'):
        source.reconstruct(tmp_path)
