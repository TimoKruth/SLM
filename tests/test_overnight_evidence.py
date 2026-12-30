"""Public consistency checks need only the committed aggregates."""

import json

import pytest

from tools import overnight_evidence as evidence


def read_aggregates():
    return {key: json.loads((evidence.FOLDER / (key + '.json')).read_bytes()) for key in evidence.FILES}


def test_published_comparisons_and_model_provenance():
    evidence.check(read_aggregates())


@pytest.mark.parametrize('name', ['replication', 'blind', 'packed', 'composition'])
def test_report_rejects_cross_file_drift(name):
    data = read_aggregates()
    row = data[name]
    if name == 'replication':
        row['paired']['routed_vs_likelihood']['control_only'] += 1
    elif name == 'blind':
        row['metrics'].pop('fp32-short')
    elif name == 'packed':
        row['sections']['free']['release']['matches'] -= 1
    else:
        row['coverage']['adapters']['short'] = 'wrong'
    with pytest.raises(ValueError):
        evidence.check(data)


def test_replay_can_only_select_fixed_read_only_entry_points():
    for name, row in read_aggregates().items():
        args = evidence.command(name, row)
        assert args[1] == '-m'
        if name in evidence.STUDIES:
            assert args[2:4] == ['fastcycle.supervised', 'audit']
        else:
            assert args[2] in ('fastcycle.replication_report', 'fastcycle.answer_alignment')
    with pytest.raises(ValueError):
        evidence.command('blind', dict(plan_sha256='--help'))
    with pytest.raises(KeyError):
        evidence.command('start', {})
