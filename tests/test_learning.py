"""Public CPU checks for paired data policies and recall diagnostics."""

import json
from collections import Counter

import numpy as np
import pytest

from benchmark_eval.storage import sha
from fastcycle import learning_batches as batches
from fastcycle import learning_data as data
from fastcycle import study_learning as study
from fastcycle.options import Options


def test_curriculum_moves_only_choices_inside_window():
    tasks = ['span', 'option', 'option', 'language', 'option', 'fact', 'option', 'option']
    order = batches.order(tasks, [4, 2, 3, 1, 1], 4)
    assert order == [0, 2, 1, 3, 6, 5, 7, 4]
    for bad in ([2], [0, 1, 2, -1, 3], [0, 1, 2, float('nan'), 3]):
        with pytest.raises(ValueError):
            batches.order(tasks, bad, 4)
    for seed in data.SEEDS:
        tasks = data.schedule(seed)
        assert len(tasks) == 3200
        assert all(Counter(tasks[i : i + 20]) == Counter(data.BLOCK) for i in range(0, len(tasks), 20))


def test_filters_drop_all_conflicts_and_keep_distinct_option_sets():
    stem = ('q', ('a', 'b'))
    alt = ('q', ('a', 'c'))
    row = (None, 1, 'g', 'q', '', stem)
    good = (None, 1, 'g', 'q', '', alt)
    k = ('option', 'test', 128)
    counts = Counter()
    result = data.curate({k: [row, row, good, good]}, {stem: {'a', 'b'}, alt: {'c'}}, counts)
    assert result[k] == [good]
    assert counts == {'ambiguous_target': 2, 'duplicate': 1}
    for words, reason in [
        (('a', 'b'), ' '),
        (('a', 'none of the above'), 'position_dependent'),
        (('a', 'a!'), 'punctuation_collision'),
    ]:
        assert data.quality(Options('q', words, words, 'display')) == reason.strip()


def test_balanced_stream_defers_group_reuse():
    import random

    rows = [(None, i % 2, i // 2) for i in range(10)]
    stream = data.sampler(rows, random.Random(1), True)
    result = [next(stream) for _ in rows]
    assert len({r[2] for r in result[:5]}) == 5
    assert Counter(result) == Counter(rows)


def test_held_facts_never_enter_replay_set():
    rows = [(str(i), str(i), 'g' + str(i), None, None) for i in range(2300)]
    picked = data.choose_facts(rows + rows)
    assert len({r[2] for r in picked}) == 2160
    assert len({r[1] for r in picked}) == 2160
    assert not set(picked[:1920]) & set(picked[1920:])


def test_recall_rejects_truncation_and_wrong_route(tmp_path, monkeypatch):
    labels = tmp_path / 'answers.json'
    labels.write_text(json.dumps(['Paris'] * 288))
    monkeypatch.setattr(study, 'ANSWERS', labels)
    path = tmp_path / 'probe'
    rows = [dict(method='causal', text=' PARIS ', tokens=1, limited=False) for _ in range(288)]
    rows[0].update(limited=True, tokens=16)
    rows[97]['text'] = 'Paris or London'

    def score():
        path.write_text(
            ''.join(
                json.dumps(dict(offset=i, seconds=1, outputs=rows[i : i + 8])) + '\n'
                for i in range(0, 288, 8)
            )
        )
        return study.score_recall(path, dict(count=288, sha256=sha(path)))

    assert score() == dict(exposed=95, omitted=95, instruction=96, limited=1, seconds=36)
    rows[-1]['method'] = 'option'
    with pytest.raises(ValueError):
        score()


def test_batch_width_and_option_permutation_preserve_target(monkeypatch):
    monkeypatch.setattr(data, 'UPDATES', 1)
    import random

    from fastcycle.options import Encoded

    table = data.arrays()
    data.write_row(table, 0, 0, 128, 'option', Encoded([1, 4], [[7, 2], [9, 2]]), 1, random.Random(1))
    ids, labels = batches.unpack(table, 'option', 0)
    assert ids[0, labels[0, 1 + labels[0, 0]] - 1] == 9
    assert labels[0, 0] == 1
    assert np.all(labels[0, 3:] == -1)


def test_portable_evidence_detects_mismatched_history():
    from tools.portable_evidence import ROOT, check

    def load(study):
        return json.loads((ROOT / 'reports' / f'{study}-2026-12-30' / 'aggregate.json').read_bytes())

    prior = load('long197')
    data = load('ablation')
    check(prior, data)
    data['metrics']['margin2']['by_route']['causal']['empty'] += 1
    with pytest.raises(ValueError, match='Mismatched historical control'):
        check(prior, data)


def test_recall_spacing_holds_examples_and_updates_fixed():
    from fastcycle import recall_data as r

    for seed in r.SEEDS:
        schedules = {k: list(r.schedule(k, seed)) for k in r.KINDS}
        for batches0 in schedules.values():
            assert len(batches0) == 960
            assert Counter(j for ids, _ in batches0 for j in ids) == dict.fromkeys(range(240), 32)
            assert all(len(set(ids)) == 8 for ids, _ in batches0)
        assert [x for x, _ in schedules['spaced']] == [x for x, _ in schedules['varied']]
        assert {k for _, k in schedules['varied']} == {0, 1, 2, 3}
        for i, group in enumerate(r.group_ids(seed)):
            assert set(group) == {j for ids, _ in schedules['blocked'][i * 160 : (i + 1) * 160] for j in ids}
        assert len({j for ids, _ in schedules['spaced'][:30] for j in ids}) == 240
    assert r.TEST not in r.HEADERS


def test_recall_metrics_keep_changed_instruction_separate():
    from fastcycle.study_recall import metrics

    rows = [
        dict(method='causal', stop_reason='complete', generated='Coffee', generated_tokens=1)
        for i in range(576)
    ]
    rows[0].update(stop_reason='token_limit', generated_tokens=16)
    rows[244]['generated'] = 'tea'
    rows[-1]['generated'] = ''
    score, hits = metrics(rows, ['coffee'] * 576, 30125101)
    assert score['original'] == score['instruction'] == 239
    assert score['omitted'] == 95
    assert sum(score['groups']) == 239
    assert hits[0] == hits[244] == hits[-1] == 0


def test_published_learning_report_rejects_mismatched_comparisons():
    from tools.learning_evidence import REPORTS, check

    result = json.loads((REPORTS / 'aggregate.json').read_bytes())
    check(result)
    result['recall']['raw2']['omitted'] = 97
    with pytest.raises(ValueError, match='recall'):
        check(result)
    result['recall']['raw2']['omitted'] = 2
    result['training']['ordered1']['trainable'] += 1
    with pytest.raises(ValueError, match='Endpoint'):
        check(result)


def test_raw_curriculum_is_a_permutation_with_frozen_nonchoice_slots(monkeypatch):
    from fastcycle import study_curriculum as c

    tasks = ['option', 'fact', 'option', 'span', 'language'] * 160
    monkeypatch.setattr(c.first.data, 'schedule', lambda _: tasks)
    monkeypatch.setattr(c, 'table', lambda name, seed: name)

    def fake_unpack(records, task, i):
        assert records == 'raw' and tasks[i] == task
        return np.array([[0, i]]), np.ones((1, 2))

    monkeypatch.setattr(c, 'unpack', fake_unpack)
    losses = list(range(320, 0, -1))
    slots = [row[-1] for row in c.batches(1, losses)]
    assert sorted(slots) == list(range(800))
    assert all(
        i == j or (tasks[i] == tasks[j] == 'option' and i // 400 == j // 400) for i, j in enumerate(slots)
    )
    assert slots[0] == 397 and slots[400] == 797
