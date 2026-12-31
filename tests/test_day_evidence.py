import json

import pytest

from tools.day_evidence import ROOT, check_capped


def test_capped_counts_and_gate():
    def read():
        return json.loads((ROOT / 'reports/lexical-2026-12-31/aggregate.json').read_bytes())

    check_capped(read())
    for path in [
        ('advance',),
        ('all', 'correct', 'half'),
        ('many', 'paired', 'half', 'candidate_only'),
        ('coverage', 'by_source', 'snli'),
        ('fit', 'steps'),
        ('fit', 'battery', 'minimum'),
    ]:
        data = read()
        row = data
        for key in path[:-1]:
            row = row[key]
        row[path[-1]] = True if path == ('advance',) else 0
        with pytest.raises(ValueError):
            check_capped(data)
