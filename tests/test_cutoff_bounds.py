from itertools import product

import pytest

from tools.cutoff_bounds import bounds, summarize


def test_all_two_pair_outcomes():
    # 0 = wrong, 1 = correct, 2 = length stop. Try every placement of each.
    for outcomes in product(range(3), repeat=8):
        pairs = (outcomes[:4], outcomes[4:])
        full = sum(p.count(1) == 4 for p in pairs)
        after = sum(0 not in p for p in pairs)
        limits = bounds(dict(tasks=8, correct=outcomes.count(1), cutoffs=outcomes.count(2), pairs=full))
        assert limits['correct'] == (outcomes.count(1), 8 - outcomes.count(0))
        assert full == limits['pairs'][0] <= after <= limits['pairs'][1] <= 2


@pytest.mark.parametrize(
    'bad', [dict(tasks=7), dict(cutoffs=5), dict(pairs=2), dict(pairs=True), dict(correct=-1)]
)
def test_bad_inventory(bad):
    with pytest.raises(ValueError):
        bounds(dict(tasks=8, correct=4, cutoffs=2, pairs=1) | bad)


def test_published_direction_is_robust_only_for_specific_outcomes():
    data = summarize()
    for study, deficits, pair_gains in [('weighting', (2, 16), (11, 16)), ('neighbors', (26, 58), (2, 12))]:
        rows = list(data[study].values())
        assert len(rows) == 6
        misses = [-r['seen']['correct']['upper'] for r in rows]
        gains = [r['changed']['pairs']['lower'] for r in rows]
        assert (min(misses), max(misses)) == deficits
        assert (min(gains), max(gains)) == pair_gains
    assert min(r['changed']['correct']['lower'] for r in data['neighbors'].values()) == 0
