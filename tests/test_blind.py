"""Small synthetic tests for pre-grading isolation, draw exclusions and paired analysis."""

import json
from types import SimpleNamespace

import pytest

from fastcycle import adapter_panel as panel
from fastcycle import study_blind as study


def test_fresh_groups_exclude_previous_requests_and_their_siblings(tmp_path, monkeypatch):
    prior = 'old'
    sibling = 'sibling'
    rows = []
    for i, prompt in enumerate(
        [
            prior,
            sibling,
            'training duplicate',
            'training group',
            'confirmation sibling',
            'shared passage',
            'new',
            'another',
        ]
    ):
        rows.append(
            dict(
                prompt=prompt, group=['a', 'a', 'b', 'c', 'd', 'e', 'f', 'g'][i], source='gsm8k', split='dev'
            )
        )
    rows.extend(
        [
            dict(prompt='training duplicate', group='t', split='train'),
            dict(prompt='another train', group='c', split='train'),
        ]
    )
    (tmp_path / 'records.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (tmp_path / 'confirmation.jsonl').write_text(
        json.dumps(dict(prompt='reserved', group='d', split='confirmation')) + '\n'
    )
    monkeypatch.setattr(panel, 'DATA', tmp_path)
    monkeypatch.setattr(panel, 'exclusions', lambda: (set(), {prior}, {'shared passage'}))
    monkeypatch.setattr(panel, 'parent', lambda: None)
    monkeypatch.setattr(panel, 'load_tokenizer', lambda files: None)
    monkeypatch.setattr(panel, 'body_key', lambda p: p)
    monkeypatch.setattr(panel, 'eligible', lambda *args: True)
    monkeypatch.setattr(panel, 'method', lambda tok, p: 'option' if p == 'new' else 'causal')
    monkeypatch.setattr(panel, 'SPLITS', {'train': 2, 'dev': 8, 'confirmation': 1})
    monkeypatch.setattr(panel, 'MINIMUM', 1)
    records, coverage = panel.collect('test')
    assert {r['prompt'] for r in records} == {'new', 'another'}
    assert coverage['items'] == 2
    assert panel.collect('test') == (records, coverage)


def test_sealed_key_stays_closed_on_incomplete_or_drifting_outputs(tmp_path, monkeypatch):
    # There is deliberately no key. None of these failures may attempt to open it.
    row = dict(method='causal', generated='sample', generated_tokens=1, stop_reason='complete')
    records = {name: [row] for name in study.ARMS}
    with pytest.raises(ValueError, match='Missing complete passes'):
        study.unlock(tmp_path, {}, ['question'], dict(records, **{'fp32-base': []}), None)
    with pytest.raises(ValueError, match='Unintended'):
        study.unlock(
            tmp_path, {}, ['question'], dict(records, **{'int8-both': [dict(row, generated='other')]}), None
        )
    with pytest.raises(ValueError, match='Invalid route'):
        study.unlock(
            tmp_path,
            {},
            ['question'],
            dict(records, **{'fp32-base': [dict(row, generated_tokens=256)]}),
            None,
        )
    option = dict(row, method='option', generated='blue')
    monkeypatch.setattr(study, 'method', lambda tok, p: 'option')
    tok = SimpleNamespace(encode=lambda text: SimpleNamespace(ids=[1]))
    for answer, reason in [('green', 'Invalid selection'), ('red', 'Unintended')]:
        options = {name: [option] for name in study.ARMS}
        options['fp32-short'] = [dict(option, generated=answer)]
        with pytest.raises(ValueError, match=reason):
            study.unlock(tmp_path, {}, ['Pick.\nA. blue\nB. red'], options, tok)


def test_paired_results_stratify_by_source_and_route():
    first = [1, 0, 0, 0]
    second = [0, 1, 1, 1]
    result = study.delta(
        [('one', 'option'), ('one', 'causal'), ('two', 'causal'), ('two', 'causal')], first, second
    )
    assert result['interval_pp'] == [50, 50] and result['delta_pp'] == 50
    assert result['candidate_only'] == 3 and result['control_only'] == 1
    with pytest.raises(ValueError):
        study.delta([], [], [])


def test_unblind_requires_both_reconstruction_and_digest(tmp_path, monkeypatch):
    from benchmark_eval.storage import sha, write

    key = tmp_path / 'sealed/records.json'
    key.parent.mkdir()
    rows = [dict(prompt='hello')]
    write(key, dict(seed='private', records=rows))
    plan = dict(coverage=dict(key=sha(key), draw={'items': 1}))
    row = dict(method='causal', generated='ok', generated_tokens=1, stop_reason='complete')
    records = {arm: [row] for arm in study.ARMS}
    monkeypatch.setattr(study, 'collect', lambda seed: (rows, {'items': 1}))
    assert study.unlock(tmp_path, plan, ['hello'], records, None) == rows
    with pytest.raises(ValueError, match='reconstruction'):
        study.unlock(tmp_path, plan, ['edited'], records, None)
    key.write_text('broken')
    with pytest.raises(ValueError, match='Key drift'):
        study.unlock(tmp_path, plan, ['hello'], records, None)
