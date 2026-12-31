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


def test_qwen_weight_and_distinct_draw_checks(capsys):
    from tools.portable_evidence import check_references

    data = read_aggregates()
    path = evidence.FOLDER.parent / 'gap-2026-12-30' / 'panel.json'

    def verify(panel):
        check_references(panel, data['replication'], data['fallback'])

    verify(json.loads(path.read_bytes()))
    text = capsys.readouterr().out
    assert '+78 -21, net 57, including 50 on choices' in text
    assert '+75 -28, net 47, including 48 on choices' in text
    for target, new in [
        (('slm', 'coverage', 'short'), 'other'),
        (('slm', 'coverage', 'base'), 'other'),
        (('references', 'qwen38', 'model'), 'other'),
        (('references', 'qwen4', 'journal'), data['replication']['references']['qwen4']['journal']),
        (('metrics', 'qwen38', 'by_route', 'option', 'cutoffs'), -1),
        (('paired', 'qwen38_vs_primary', 'candidate_only'), 57),
        (('paired', 'qwen4_vs_primary', 'delta_pp'), 0),
    ]:
        panel = json.loads(path.read_bytes())
        row = panel
        for key in target[:-1]:
            row = row[key]
        row[target[-1]] = new
        with pytest.raises(ValueError):
            verify(panel)
