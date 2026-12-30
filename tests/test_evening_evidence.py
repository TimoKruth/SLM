import json

import pytest

from tools import evening_evidence as evidence
from tools import recall_evidence


def report(name):
    return json.loads((evidence.REPORTS / f'{name}.json').read_bytes())


def original():
    return (evidence.REPORTS / 'aggregate.json').read_bytes()


def test_public_selection_recomputed():
    d = report('merge')
    evidence.check_merge(d, original())
    d['selection']['policy'] = 'shared-dual'
    with pytest.raises(ValueError, match='Selection'):
        evidence.check_merge(d, original())


def test_cache_rejects_drift_between_claim_and_scores():
    d = report('cache')
    evidence.check_cache(d)
    d['metrics']['direct1']['joint'] -= 1
    with pytest.raises(ValueError, match='outputs'):
        evidence.check_cache(d)


def test_recall_rejects_loss_of_controls():
    d = report('recall')
    baseline = report('aggregate')
    recall_evidence.check(d, baseline)
    d['metrics']['blocked2']['groups'].pop()
    with pytest.raises(ValueError, match='groups'):
        recall_evidence.check(d, baseline)


def test_limit_and_mains_are_independent():
    d = report('cache')
    evidence.check_time('cache', d)
    d['powerwatch']['mains'] -= 1
    with pytest.raises(ValueError, match='mains'):
        evidence.check_time('cache', d)
    d['powerwatch']['mains'] += 1
    d['seconds'] += 0.1
    with pytest.raises(ValueError, match='deadline'):
        evidence.check_time('cache', d)


def test_panel_rejects_replaced_weights_and_route_pair_drift():
    d = report('evening')
    merge = report('merge')
    evidence.check_panel(d, merge)
    d['models']['candidate']['weights'] = d['models']['control']['weights']
    with pytest.raises(ValueError, match='policy'):
        evidence.check_panel(d, merge)
    d = report('evening')
    d['by_route']['option']['candidate_only'] += 1
    with pytest.raises(ValueError, match='pairs'):
        evidence.check_panel(d, merge)


def test_filter_requires_matched_fact_exposure():
    d = report('filter')
    evidence.check_filter(d, original())
    d['coverage']['seeds']['30125002']['groups']['fact'] -= 1
    with pytest.raises(ValueError, match='Factual'):
        evidence.check_filter(d, original())


def test_queue_analysis_is_bound_to_matching_exposure():
    d = report('queues')
    filtered = (evidence.REPORTS / 'filter.json').read_bytes()
    evidence.check_queues(d, original(), filtered)
    d['seeds']['1']['mrpc']['examples'] += 1
    with pytest.raises(ValueError, match='Source coverage'):
        evidence.check_queues(d, original(), filtered)
