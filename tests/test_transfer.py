"""CPU checks for the one-shot exam. No workstation artifacts or external services."""

import json
import re
from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

from fastcycle import exam_keys, exam_reference, exam_report, study_exam
from fastcycle.adapter import displayed, split_request
from fastcycle.challenge import generate
from fastcycle.transfer_worker import targets
from slm.breadth import BENCHMARK47_FAMILIES


def test_equal_loss_per_question():
    ids = np.array([[1, 4, 7, 5, 8, 2, 0], [1, 4, 7, 2, 0, 0, 0]])
    mask = np.array([[0, 0, 1, 1, 1, 1, 0], [0, 0, 1, 1, 0, 0, 0]])
    idx, labels, weights = targets(ids, mask)
    assert np.allclose(np.bincount(idx // 6, weights=weights), [1, 1])
    assert labels[weights > 0].tolist() == [7, 5, 8, 2, 7, 2]
    mask[1] = 0
    with pytest.raises(ValueError, match='Empty answer'):
        targets(ids, mask)


@pytest.mark.parametrize('seed', [0, 34, 197, 397, 'other'])
def test_private_exam(seed):
    tasks, keys = generate(seed)
    assert generate(seed) == (tasks, keys)
    assert all(set(t) == {'prompt', 'id', 'kind', 'source'} and t['kind'] == 'external' for t in tasks)
    assert Counter(k['family'] for k in keys) == dict.fromkeys(BENCHMARK47_FAMILIES, 40)
    groups = defaultdict(list)
    positions = defaultdict(Counter)
    for t, k in zip(tasks, keys, strict=True):
        groups[k['group']].append(k)
        q, rule = split_request(study_exam.contract(t['prompt']))
        assert rule and q == t['prompt'].rsplit('\n\n', 1)[0]
        assert [x[1] for x in displayed(q)] == k['choices']
        assert exam_keys.grade(k, k['value'])
        if k['choices']:
            positions[k['family']][k['choices'].index(k['value'])] += 1
            for i, option in enumerate(k['choices']):
                label = 'ABCD'[i]
                for answer in (label, option, label + '. ' + option):
                    assert exam_keys.grade(k, answer) == (option == k['value'])
    assert len(positions) == 9 and all(c == dict.fromkeys(range(4), 10) for c in positions.values())
    assert len(groups) == 260
    for a, b in groups.values():
        assert a['choices'] == b['choices'] and a['value'] != b['value']


def test_math_oracles_from_visible_prompt():
    tasks, keys = generate('synthetic')
    count = 0
    for t, k in zip(tasks, keys, strict=True):
        if k['family'] != 'mathematics':
            continue
        prompt = t['prompt']
        values = list(map(int, re.findall(r'\d+', prompt)))
        if 'boxes' in prompt:
            a, b, c = values
            expected = sum([b] * a) - c
        elif 'passengers' in prompt:
            a, b, c = values
            expected = c + a - b
        elif 'Table:' in prompt:
            expected = sum(values)
        else:
            a, b = values
            expected, rem = divmod(a, b)
            assert rem == 0
        assert str(expected) == k['value']
        count += 1
    assert count == 40


def test_overlap_rejected_before_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(exam_keys, 'DATA', tmp_path)
    (tmp_path / 'records.jsonl').write_text(json.dumps(dict(prompt='a    b', split='train')) + '\n')
    with pytest.raises(ValueError, match='overlap'):
        exam_keys.check_overlap([dict(prompt='A B\nA. option\n\nInstruction')])


def test_cutoffs_and_conflicting_answers_fail():
    k = dict(value='Perth', choices=['Lima', 'Perth', 'Bern', 'Rome'])
    for text in ['B. Rome', 'A. Perth', 'B or A', 'Probably Perth', 'Final answer: B\nFinal answer: A', '']:
        assert not exam_keys.grade(k, text)
    assert not exam_keys.grade(k, 'B', True)
    assert exam_keys.grade(k, 'Final answer: PERTH')
    assert exam_keys.grade(dict(value='3', choices=[]), '3.0')


def test_sealed_until_five_complete_journals():
    fake = {arm: [None] * 520 for arm in [*study_exam.ARMS, *exam_reference.MODELS]}
    fake['candidate'].pop()
    with pytest.raises(ValueError, match='complete arms'):
        exam_report.unlock(fake)


def test_paired_statistics_preserve_groups():
    _, keys = generate('test')
    first = set()
    hits = []
    for k in keys:
        hits.append(k['group'] not in first)
        first.add(k['group'])
    assert exam_keys.metrics(keys, hits)['both'] == 0
    assert exam_keys.metrics(keys, hits)['correct'] == 260
    assert exam_keys.interval(keys, [False] * 520, hits) == [50.0, 50.0]


def test_guard_exempts_only_owned_process_tree(monkeypatch):
    owner = object()
    foreign = SimpleNamespace(
        info=dict(name='ollama'), parents=lambda: [], cmdline=lambda: ['ollama', 'runner']
    )
    child = SimpleNamespace(info=dict(name='ollama'), parents=lambda: [owner], cmdline=foreign.cmdline)
    db = SimpleNamespace(
        execute=lambda *_: SimpleNamespace(
            fetchone=lambda: (exam_reference.time.time(), 'AC Power', 'normal')
        )
    )
    from contextlib import nullcontext

    monkeypatch.setattr(exam_reference.sqlite3, 'connect', lambda *a, **k: nullcontext(db))
    monkeypatch.setattr(exam_reference.subprocess, 'check_output', lambda *a, **k: b'1')
    monkeypatch.setattr(exam_reference, 'active_jobs', lambda: [])
    processes = [child]
    monkeypatch.setattr(exam_reference.psutil, 'process_iter', lambda *_: processes)
    exam_reference.runtime_guard(owner)
    processes.append(foreign)
    with pytest.raises(ValueError, match='Competing'):
        exam_reference.runtime_guard(owner)


def test_unauthorized_reference_budget(monkeypatch, tmp_path):
    monkeypatch.setattr(exam_reference, 'verify', lambda *args: (tmp_path, 'digest'))
    with pytest.raises(ValueError, match='Budget'):
        exam_reference.launch('qwen4', 'digest', 3601)


def test_valid_choice_diagnostic_counts_wrong_and_invalid_separately():
    key = dict(choices=['red', 'blue', 'pink', 'black'], value='pink')
    rows = [dict(text=v, cutoff=False, method='greedy') for v in ['A', 'pink', 'A. pink', 'none']]
    result = exam_report.diagnostics([key] * 4, rows, [False, True, False, False])
    assert result == dict(valid_choice_responses=2, correct_by_method={'greedy': 1})


def test_retired_pilot_excluded(monkeypatch):
    items = [dict(id=str(i), source='demo', kind='text') for i in range(1073)]
    monkeypatch.setattr(study_exam, 'load_tasks', lambda *_: items)
    monkeypatch.setattr(study_exam, 'select', lambda tasks: tasks[::20][:52])
    monkeypatch.setattr(study_exam, 'journal', lambda *_: items)
    monkeypatch.setattr(study_exam, 'sha', lambda *_: study_exam.DEV_SHA256)
    result = study_exam.development()
    assert len(result) == 1021
    assert {t['id'] for t, _ in result}.isdisjoint({t['id'] for t in items[::20][:52]})


def test_metadata_correction_rejects_renderer_and_mode_changes():
    from fastcycle.exam_inventory import validate_change

    prior = dict(
        thinking=dict(default='high', values=[False, 'low', 'medium', 'high', 'xhigh', 'max']),
        renderer='qwen4',
    )
    current = dict(
        thinking=dict(default='high', values=[False, 'off', 'low', 'high', 'xhigh']), renderer='qwen4'
    )
    validate_change(prior, current)
    with pytest.raises(ValueError, match='renderer'):
        validate_change(prior, dict(current, renderer='wrong'))
    with pytest.raises(ValueError, match='modes'):
        validate_change(prior, dict(current, thinking=dict(default='high', values=['high'])))
