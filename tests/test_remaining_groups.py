import json

import pytest

from tools.remaining_groups import LATEST, PASSAGE, combined, deficits, remaining


def test_preflight_has_no_private_dependency():
    receipt = json.loads(PASSAGE.read_bytes())
    limits = remaining(receipt)
    assert limits == {'aqua_rat': 1407, 'medqa': 36, 'logiqa': 58, 'race': 172}
    assert deficits(remaining(receipt), dict.fromkeys(limits, 64)) == {'medqa': 28, 'logiqa': 6}
    assert not deficits(remaining(receipt), dict.fromkeys(limits, 32))
    assert deficits(remaining(receipt), {'new': 3}) == {'new': 3}


def test_reject_broken_inventory():
    receipt = json.loads(PASSAGE.read_bytes())
    c = receipt['coverage']
    with pytest.raises(ValueError):
        deficits(remaining(receipt), {'race': True})
    c['choice_dev']['medqa'] += 1
    with pytest.raises(ValueError, match='Panel count'):
        remaining(receipt)
    c['items'] += 1
    with pytest.raises(ValueError, match='retired count'):
        remaining(receipt)
    c['capacity']['medqa']['rows'] -= 1
    with pytest.raises(ValueError, match='row accounting'):
        remaining(receipt)


def test_merged_limits_preserve_sources_omitted_from_new_draw():
    assert combined([PASSAGE, LATEST]) == {'aqua_rat': 1359, 'medqa': 36, 'logiqa': 58, 'race': 124}
    with pytest.raises(ValueError, match='out of order'):
        combined([LATEST, PASSAGE])
