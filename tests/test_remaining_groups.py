import json

import pytest

from tools.remaining_groups import LATEST, deficits, remaining


def test_preflight_has_no_private_dependency():
    receipt = json.loads(LATEST.read_bytes())
    limits = remaining(receipt)
    assert limits == {'aqua_rat': 1407, 'medqa': 36, 'logiqa': 58, 'race': 172}
    assert deficits(receipt, dict.fromkeys(limits, 64)) == {'medqa': 28, 'logiqa': 6}
    assert not deficits(receipt, dict.fromkeys(limits, 32))
    assert deficits(receipt, {'new': 3}) == {'new': 3}


def test_reject_broken_inventory():
    receipt = json.loads(LATEST.read_bytes())
    c = receipt['coverage']
    with pytest.raises(ValueError):
        deficits(receipt, {'race': True})
    c['choice_dev']['medqa'] += 1
    with pytest.raises(ValueError, match='Panel count'):
        remaining(receipt)
    c['items'] += 1
    with pytest.raises(ValueError, match='retired count'):
        remaining(receipt)
    c['capacity']['medqa']['rows'] -= 1
    with pytest.raises(ValueError, match='row accounting'):
        remaining(receipt)
