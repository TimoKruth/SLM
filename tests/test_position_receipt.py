import json

import pytest

from tools.position_receipt import REPORT, ROOT, check, count_batches


def record():
    return json.loads(REPORT.read_bytes()), json.loads((ROOT / 'research/experiments.json').read_bytes())


def test_position_receipt():
    check(*record())
    for key, value in [
        ('initial_charge', 101),
        ('last_charge', 101),
        ('minimum_charge', -1),
        ('deadline', '2026-12-31T19:14:52.839+01:00'),
        ('closed', '2026-12-31T19:14:51.100+01:00'),
        ('reason', 'Other'),
        ('power', {'run': 1}),
        ('fits', 31),
        ('steps', 12289),
        ('stop', False),
        ('graded', True),
        ('outputs', 36864),
        ('inventory_sha256', 'x'),
    ]:
        d, rows = record()
        d[key] = value
        with pytest.raises(ValueError):
            check(d, rows)


def test_wrong_registration():
    for key, value in [('status', 'completed'), ('when', '2026-12-31'), ('runs', []), ('evidence', [])]:
        d, rows = record()
        row = next(r for r in rows if r['id'] == 'answer-position')
        row[key] = value
        with pytest.raises(ValueError, match='registration'):
            check(d, rows)


def test_saved_batch_inventory(tmp_path):
    p = tmp_path / 'journal'
    batch = dict(offset=0, ids={'a': [[]] * 8})
    raw = json.dumps(batch)
    p.write_text(raw + '\n')
    assert count_batches(p, ['a']) == 8
    for invalid in [raw, raw + '\n' + raw + '\n', json.dumps(dict(offset=0, ids={'a': [[]] * 7})) + '\n']:
        p.write_text(invalid)
        with pytest.raises(ValueError):
            count_batches(p, ['a'])
    p.write_text(raw + '\n')
    with pytest.raises(ValueError):
        count_batches(p, ['a', 'b'])
