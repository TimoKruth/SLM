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


def assert_tampering_detected(folder, verify, paths):
    raw = (ROOT / f'reports/{folder}-2026-12-31/aggregate.json').read_bytes()
    verify(json.loads(raw))
    for path in paths:
        d = json.loads(raw)
        row = d
        for key in path[:-1]:
            row = row[key]
        field = path[-1]
        row[field] = not row[field] if isinstance(row[field], bool) else -1
        with pytest.raises(ValueError):
            verify(d)


def test_binding_exposures_and_primary_contrast():
    from tools.day_evidence import check_day

    assert_tampering_detected(
        'binding-cpu',
        check_day,
        [
            ('metrics', 'mixed-b1', 'training', 'tokens'),
            ('training', 'typed-a2', 'cache_bytes'),
            ('scores', 'mixed1', 'taught', 'joint'),
            ('paired', 'mixed-extra1_vs_mixed1', 'control_only'),
            ('coverage', 'updates'),
            ('battery', 'minimum'),
            ('promising',),
        ],
    )


def test_memory_rejection_and_storage():
    from tools.day_evidence import check_memory

    assert_tampering_detected(
        'memory',
        check_memory,
        [
            ('arms', 'combined', 'relation', 'reused'),
            ('arms', 'words', 'taught', 'joint', 'forced'),
            ('arms', 'shared', 'omitted', 'instruction', 'accepted'),
            ('paired', 'combined', 'candidate_only'),
            ('sizes', 'a', 'word_mean'),
            ('stages', 'fit-a'),
            ('promising',),
        ],
    )


def test_readout_layout_and_exposures():
    from tools.day_evidence import check_readout

    assert_tampering_detected(
        'readout',
        check_readout,
        [
            ('setup', 'a', 'bytes'),
            ('metrics', 'local-a1', 'training', 'tokens'),
            ('scores', 'persistent2', 'taught', 'all_four'),
            ('paired', '1', 'tasks'),
            ('promising',),
        ],
    )


def test_context_source_partitions_and_repeated_choices():
    from tools.day_evidence import check_context

    assert_tampering_detected(
        'context-choice',
        check_context,
        [
            ('coverage', 'training'),
            ('fit', 'first', 'steps'),
            ('all', 'correct', 'control'),
            ('small', 'changed', 'mean'),
            ('many', 'paired', 'first', 'control_only'),
            ('previous_changes',),
            ('advance',),
        ],
    )


def test_authors_gates_and_paired_counts():
    from tools.day_evidence import check_authors

    assert_tampering_detected(
        'author-pairs',
        check_authors,
        [
            ('setup', 'b', 'bytes'),
            ('training', 'learned-a1', 'gates', 0, 0),
            ('metrics', 'uniform-b1', 'taught', 'changed', 'pairs'),
            ('scores', 'learned2', 'omitted', 'new', 'other'),
            ('paired', '1', 'candidate'),
            ('promising',),
        ],
    )


def test_support_draw_and_evidence_contrasts():
    from tools.day_evidence import check_support

    assert_tampering_detected(
        'support',
        check_support,
        [
            ('coverage', 'draw', 'scanned', 'train'),
            ('coefficients', 'scale', 0),
            ('models', 'prior', 'loss'),
            ('index', 'documents'),
            ('correct', 'supported'),
            ('paired', 'vs_prior', 'candidate_only'),
            ('macro_pp',),
            ('advance',),
        ],
    )


def test_scale_pairing_routing_and_cache_comparisons():
    from tools.day_evidence import check_scale

    assert_tampering_detected(
        'scale',
        check_scale,
        [
            ('coverage', 'updates'),
            ('training', 'scaled-a6', 'gates', 1, 1),
            ('routing', '2', 0),
            ('sign_probability',),
            ('median_change',),
            ('cache', 'comparisons', 5, 'direct_first'),
            ('cache', 'checked'),
            ('cache', 'seconds'),
            ('promising',),
        ],
    )


def test_interaction_alignment_counts_and_masks():
    from tools.day_evidence import check_interaction

    assert_tampering_detected(
        'interaction',
        check_interaction,
        [
            ('coverage', 'train', 'clipped', 'options'),
            ('fits', 'uniform1', 'max_error'),
            ('fits', 'attention2', 'init'),
            ('many', 'alignment', 'candidate'),
            ('all', 'alignment', 'candidate_only'),
            ('small', 'changed', 'attention'),
            ('advance',),
        ],
    )


def test_registered_campaign_times_links_and_coverage():
    from tools.day_evidence import completed

    def rows():
        return json.loads((ROOT / 'research/experiments.json').read_bytes())

    assert 'scale' in dict(completed(rows()))
    for field, value in [
        ('when', '2026-12-31 16:36:04–16:57:54'),
        ('runs', ['context-choice-2026-12-31']),
        ('status', 'planned'),
        ('evidence', []),
        ('evidence', ['reports/new-2026-12-31/aggregate.json']),
    ]:
        records = rows()
        next(r for r in records if r['id'] == 'selector-scale')[field] = value
        with pytest.raises(ValueError):
            completed(records)
    with pytest.raises(ValueError, match='Overlapping'):
        completed(list(reversed(rows())))


def test_weighting_secondary_arms_and_seed_level_gate():
    from tools.day_evidence import check_weighting

    assert_tampering_detected(
        'weighting',
        check_weighting,
        [
            ('coverage', 'updates'),
            ('setup', 'b', 'frequencies'),
            ('training', 'rare-b5', 'init'),
            ('metrics', 'base-a6', 'omitted', 'new', 'cutoffs'),
            ('paired', 'double5', 'candidate'),
            ('scores', 'both3', 'taught', 'changed', 'pairs'),
            ('routing', 'rare4'),
            ('sign_probability',),
            ('promising',),
        ],
    )


def test_neighbor_pairs_and_counts():
    from tools.day_evidence import check_neighbors

    assert_tampering_detected(
        'neighbors',
        check_neighbors,
        [
            ('coverage', 'draw', 'edges'),
            ('coverage', 'halves', 'b', 'targets'),
            ('scores', 'both1', 'omitted', 'changed', 'cutoffs'),
            ('paired', 'both6', 'control_only'),
            ('routing', 'base2'),
            ('median_change',),
            ('promising',),
        ],
    )
