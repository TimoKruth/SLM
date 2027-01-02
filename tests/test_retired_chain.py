"""Verify every nested inventory on the workstation in one development scan."""

from importlib import import_module

import pytest


@pytest.mark.local_data
def test_conditional_inventory_chain(monkeypatch):
    # Counts recorded at each boundary before consolidating the workstation checks.
    expected = {
        'interleave': (8370, 8594, 775, 0),
        'tandem': (8726, 8950, 775, 356),
        'rival': (11390, 11970, 915, 2668),
        'blank': (11774, 12354, 915, 3052),
        'switch': (12030, 12610, 915, 3308),
        'passage': (12286, 12866, 915, 3564),
        'precision': (12382, 12962, 915, 3660),
        'retention': (12606, 13186, 915, 3884),
        'conditional': (12926, 13506, 915, 4204),
    }
    visits = []

    def checked(name, original):
        def verify():
            result = original()
            (groups, prompts, bodies), practice, *extra = result
            stems = extra[0] if extra else ()
            assert len(practice.groups) == 4832
            assert tuple(map(len, (groups, prompts, bodies, stems))) == expected[name]
            visits.append(name)
            return result

        return verify

    for name in expected:
        module = import_module('fastcycle.retired_' + name)
        monkeypatch.setattr(module, 'exclusions', checked(name, module.exclusions))

    from fastcycle import retired_conditional

    retired_conditional.exclusions()
    assert visits == list(expected)
