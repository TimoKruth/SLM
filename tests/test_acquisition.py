import json
from collections import Counter

import pytest

from fastcycle import acquisition_data as data
from fastcycle import study_acquisition as study
from tools import acquisition_evidence as evidence


def test_spacing_holds_whole_batches_and_multiplicity_fixed():
    for seed in data.SEEDS:
        spaced, cluster = [list(data.schedule(seed, flag)) for flag in (False, True)]
        assert data.validate(spaced, cluster) == [12, 3]
        assert Counter(spaced) == Counter(cluster)
        replacement = cluster.copy()
        replacement[1] = replacement[0]
        with pytest.raises(ValueError, match='intact'):
            data.validate(spaced, replacement)
        reordered = cluster.copy()
        frame, ids = reordered[0]
        reordered[0] = (frame, tuple(reversed(ids)))
        with pytest.raises(ValueError, match='intact'):
            data.validate(spaced, reordered)
        with pytest.raises(ValueError, match='Spacing'):
            data.validate(spaced, spaced)


def test_controlled_headers_and_held_wording():
    kind, variants = data.transform('Who wrote the midnight story?')
    assert kind == 'author'
    assert data.transform('Who wrote the midnight story? Why?') is None
    row = dict(questions=variants)
    assert len(set(data.frames(row, True))) == 8
    assert len(set(data.frames(row, False))) == 4
    assert set(data.frames(row, True)) & set(data.probes(row)) == {data.probes(row)[0]}
    assert data.TEST not in data.HEADERS


def test_crossover_uses_opposite_half_for_same_question():
    a = {'joint': [1] * 96 + [0] * 96}
    b = {'joint': [0] * 96 + [1] * 96}
    assert study.combine(a, b)['joint'] == [1] * 192
    assert study.combine(b, a)['joint'] == [0] * 192
    with pytest.raises(ValueError):
        study.combine(a, {'joint': [1] * 190})


def test_scoring_requires_correct_answers_under_all_four_forms():
    rows = [
        dict(method='causal', stop_reason='complete', generated=' A ', generated_tokens=1) for _ in range(768)
    ]
    rows[0].update(stop_reason='token_limit', generated_tokens=16)
    rows[-1]['generated'] = 'other'
    m = study.hits(rows, ['a'] * 192)
    assert list(map(sum, m.values())) == [191, 192, 192, 191, 190]
    rows[0]['method'] = 'span'
    with pytest.raises(ValueError):
        study.hits(rows, ['a'] * 192)


def test_two_seeds_with_opposite_order():
    assert len(set(study.ARMS)) == 16
    assert [s[:-1] for s in study.ARMS[:8]] == [s[:-1] for s in reversed(study.ARMS[8:])]
    assert study.spec('rewrite-cluster-b2') == (data.SEEDS[1], 'b', True, True)
    assert study.TOTAL == 6144
    assert study.rate(24) == pytest.approx(0.0003)
    assert study.rate(data.STEPS) == pytest.approx(0.00003)


def load_report(name='aggregate'):
    return json.loads((evidence.REPORTS / f'{name}.json').read_bytes())


def test_public_evidence_requires_the_full_design():
    report = load_report()
    evidence.check(report)
    report['metrics'].pop('rewrite-spaced-a1')
    with pytest.raises(ValueError, match='Missing fit'):
        evidence.check(report)


def test_controlled_sampling_checks_exposure_and_pairs():
    report = load_report()
    row = report['metrics']['plain-spaced-a1']['training']
    row['tokens'] += 1
    with pytest.raises(ValueError, match='exposure'):
        evidence.check(report)
    row['tokens'] -= 1
    report['paired']['plain-spaced1_vs_omitted']['baseline'] += 1
    with pytest.raises(ValueError, match='paired estimate'):
        evidence.check(report)


def test_diagnostics_cannot_add_cases_or_move_successes():
    report = load_report()
    extra = load_report('diagnostic')
    evidence.check_diagnostic(report, extra)
    item = extra['plain-spaced']
    item['folds']['a1']['omitted'] += 1
    with pytest.raises(ValueError, match='Inconsistent diagnostic'):
        evidence.check_diagnostic(report, extra)
    item['folds']['a1']['omitted'] -= 1
    item['without_mentions']['1']['both_missed'] -= 1
    item['without_mentions']['1']['both_correct'] += 1
    with pytest.raises(ValueError, match='sensitivity subset'):
        evidence.check_diagnostic(report, extra)


def test_incidental_mentions_require_whole_words_in_the_opposite_half():
    rows = [dict(questions=['piece about a toy'] * 2, answer='nothing') for _ in range(192)]
    rows[0]['answer'] = 'Toy'
    rows[1]['answer'] = 'pie'
    rows[2]['answer'] = 'song'
    rows[3]['questions'] = ['song'] * 2
    assert evidence.incidental(rows) == {0}


def test_shuffle_mean_conditions_on_categories_and_matched_predictions():
    assert evidence.shuffle_mean(evidence.HALF) == 5
    assert evidence.shuffle_mean(dict.fromkeys(evidence.HALF, 0) | {'composer': 4, 'year': 6}) == 0.75
    extra = load_report('diagnostic')
    extra['plain-cluster']['folds']['b1']['expected_if_shuffled'] += 1
    with pytest.raises(ValueError, match='shuffle expectation'):
        evidence.check_diagnostic(load_report(), extra)


def test_parent_and_distinct_adapters_are_required():
    report = load_report()
    report['scores']['start']['joint'] += 1
    with pytest.raises(ValueError, match='Parent control'):
        evidence.check(report)
    report = load_report()
    fits = report['training']
    fits['plain-cluster-a1']['weights'] = fits['plain-cluster-b1']['weights']
    with pytest.raises(ValueError, match='Fit hash'):
        evidence.check(report)
