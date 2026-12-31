import json

import pytest

from tools.choice_capacity import REPORT, preflight, verify


def test_source_minimum_can_fail_even_if_enough_rows():
    data = json.loads(REPORT.read_bytes())
    verify(data)
    with pytest.raises(ValueError, match='9 sources'):
        preflight(data['by_source'], quota=200, minimum=800, min_sources=10)


def test_capacity_limits_groups_and_applies_quota():
    rows = {'one': dict(groups=3, rows=6, upper=2, counts=dict(eligible_rows=5, excluded=1))}
    assert preflight(rows, quota=2, minimum=2, min_sources=1) == (2, 1)
    with pytest.raises(ValueError, match='2 groups'):
        preflight(rows, quota=2, minimum=3, min_sources=1)


@pytest.mark.parametrize('bad', [dict(rows=3), dict(groups=2), dict(upper=0), dict(groups=True)])
def test_bad_row_accounting(bad):
    row = dict(groups=1, rows=2, upper=1, counts=dict(eligible_rows=1, context=1))
    with pytest.raises(ValueError, match='row accounting'):
        preflight({'one': row | bad}, quota=2, minimum=1, min_sources=1)
