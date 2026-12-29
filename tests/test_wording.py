import os
import time

import numpy as np
import pytest

from benchmark_eval.storage import write
from screening.worker import tick
from wording import design, launch, worker


def problem():
    return dict(
        source='gsm8k',
        prompt='Solve this math problem and explain your calculation.\n\nWhat is 23 + 4?',
        reference='#### 27',
        legacy={},
        kind='legacy_proxy',
        id='example',
    )


def test_suffix_is_held_out_and_independent_of_gold():
    task = problem()
    for style in design.HELD:
        text = design.render(task, style)
        assert text == design.render(dict(task, reference='#### 42'), style)
        assert 'explain' not in text and 'What is 23 + 4?' in text
        assert all(t.format('final number') not in text for t in design.TRAIN)
    assert len({design.render(task, s) for s in design.DESIGN['prompts']}) == 4
    with pytest.raises(ValueError):
        design.replace('Unexpected', 'gsm8k', design.TRAIN[0])


@pytest.mark.parametrize(
    'text,correct',
    [
        ('27', 1),
        ('Working\nFinal answer: 27', 1),
        ('27 or 28', 0),
        ('127', 0),
        ('Final answer: 27\nFinal answer: 28', 0),
    ],
)
def test_held_answer_policy(text, correct):
    row = dict(text=text, tokens=2, stop='special_token')
    for style in design.HELD:
        stats = design.grade(problem(), style, row, None)
        assert stats['correct'] == correct
        assert stats['short_misses'] == 1 - correct


def test_repetition_and_overlap():
    text = 'Your reply should contain the final number and nothing else. ' * 6
    row = dict(text=text, tokens=256, stop='token_limit')
    stats = design.grade(problem(), 'restricted', row, None)
    assert stats['overlap'] == stats['repetitive_cutoff'] == 1
    assert stats['short_misses'] == stats['correct'] == 0


def test_record_boundaries_and_budget():
    ids = np.array([1, 3, 2, 9, 1, 3, 2, 9, 0])
    assert design.spans(ids, ids > 0) == [(0, 4), (4, 8)]
    with pytest.raises(ValueError):
        design.spans(ids, np.ones_like(ids))
    tasks = [problem()] * 128 + [dict(source='other')] * 1141
    assert sum(len(design.tasks_for(tasks, style)) for arm in 'ABE' for style in design.variants(arm)) == 2165


def test_launch_fails_closed(tmp_path):
    for name in ('plan.json', 'coverage.json', 'E.npy'):
        (tmp_path / name).touch()
    assert launch.unused(tmp_path)
    with pytest.raises(ValueError, match='budget'):
        launch.start(tmp_path, 'bad', 10800)
    (tmp_path / 'STOP').touch()
    assert not launch.unused(tmp_path)
    with pytest.raises(ValueError, match='used'):
        launch.start(tmp_path, 'bad', 1800)


def test_control_outputs_separate_and_synced(tmp_path, monkeypatch):
    from slm import inference

    monkeypatch.setattr(worker, 'load_tasks', lambda _: [problem()])
    monkeypatch.setattr(
        inference,
        'greedy_generate',
        lambda *a, **kw: dict(
            generated='27', generated_tokens=2, token_budget=256, stop_reason='special_token'
        ),
    )
    auth = dict(parent=os.getppid(), deadline=time.time() + 60, end_monotonic=time.monotonic() + 60)

    class Model:
        def eval(self):
            pass

    worker.evaluate(tmp_path, 'B', auth, Model(), None)
    assert {p.stem for p in (tmp_path / 'B').glob('*.jsonl')} == set(design.HELD)
    for style in design.HELD:
        assert worker.read(tmp_path / 'B' / f'{style}.jsonl')['metrics']['correct'] == 1
    with pytest.raises(FileExistsError):
        worker.evaluate(tmp_path, 'B', auth, Model(), None)
    with pytest.raises(ValueError, match='Budget'):
        tick(tmp_path, dict(auth, end_monotonic=0))
    write(tmp_path / 'STOP', {})
    with pytest.raises(ValueError, match='STOP'):
        tick(tmp_path, auth)


@pytest.mark.local_data
def test_positions_and_masks():
    tok = design.Tokenizer.from_file(str(design.MODEL / 'tokenizer.json'))
    varied, pairs, coverage = design.batches(tok)
    fixed = np.load(design.PRIOR / 'B.npy', allow_pickle=False)
    assert np.array_equal(varied[1], fixed[1])
    assert np.array_equal(varied[0] == tok.token_to_id('<answer>'), fixed[0] == tok.token_to_id('<answer>'))
    assert len(pairs) == 358
    assert coverage['changed_token_positions'] == 990


def test_paired_question_endpoint():
    from tools.wording_report import joint

    data = dict(brief=[1, 0, 0, 1], restricted=[0, 0, 1, 1])
    totals, outcomes = joint([problem()] * 4, data)
    assert outcomes == [0, 0, 0, 1]
    assert totals['correct_both'] == 1
    assert totals['by_source']['gsm8k'] == dict(
        questions=4, both=1, brief_only=1, restricted_only=1, neither=1
    )
    with pytest.raises(ValueError):
        joint([problem()] * 3, data)


def test_replication_requires_all_conditions():
    from copy import deepcopy

    from tools.wording_report import gate

    fixed = dict(
        original=dict(
            by_source={'arc': dict(correct=40, scored=100)}, by_family={'mathematics': {'correct': 3}}
        ),
        joint=dict(questions=128, correct_both=4),
        math={
            style: dict(totals=dict(correct=8, short_misses=30, repetitive_cutoff=20))
            for style in design.HELD
        },
    )
    candidate = deepcopy(fixed)
    candidate['joint']['correct_both'] = 5
    candidate['original']['by_source']['arc']['correct'] = 39
    assert gate(fixed, candidate)['eligible_for_replication']
    for path, bad in [
        (('joint', 'correct_both'), 4),
        (('original', 'by_source', 'arc', 'correct'), 38),
        (('original', 'by_family', 'mathematics', 'correct'), 2),
        (('math', 'brief', 'totals', 'correct'), 7),
        (('math', 'restricted', 'totals', 'short_misses'), 31),
        (('math', 'restricted', 'totals', 'repetitive_cutoff'), 21),
    ]:
        broken = deepcopy(candidate)
        target = broken
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = bad
        assert not gate(fixed, broken)['eligible_for_replication']


def test_journal_integrity(tmp_path):
    import json

    from benchmark_eval.storage import sha
    from tools.wording_report import replay

    task = problem()
    row = dict(source=task['source'], id=task['id'], text='27', tokens=2, stop='special_token')
    row['metrics'] = design.grade(task, 'brief', row, None)
    path = tmp_path / 'brief.jsonl'

    def persist():
        path.write_text(json.dumps(row) + '\n')
        write(tmp_path / 'brief.json', dict(journal=sha(path), seconds=0.1, completed=1))

    persist()
    report, correct = replay(tmp_path, 'brief', [task], None)
    assert correct == [1] and report['totals']['correct'] == 1
    assert 'text' not in report and 'id' not in report
    assert report['exploratory_concentration']['gsm8k']['repeated_wrong'] == 0
    path.write_text('{}\n')
    with pytest.raises(ValueError, match='Journal'):
        replay(tmp_path, 'brief', [task], None)
    row['text'] = '26'
    persist()
    with pytest.raises(ValueError, match='Grading'):
        replay(tmp_path, 'brief', [task], None)
    row['id'] = 'other'
    persist()
    with pytest.raises(ValueError, match='Unpaired'):
        replay(tmp_path, 'brief', [task], None)


def test_repeated_wrong_counts_exclude_empty_and_correct(tmp_path):
    import json

    from benchmark_eval.storage import sha
    from tools.wording_report import replay

    rows = []
    tasks = []
    for i, text in enumerate(('27', '27', '26', ' 26 ', '25', '', '')):
        task = dict(problem(), id=str(i))
        tasks.append(task)
        row = dict(source=task['source'], id=task['id'], text=text, tokens=2, stop='special_token')
        row['metrics'] = design.grade(task, 'brief', row, None)
        rows.append(row)
    path = tmp_path / 'brief.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    write(tmp_path / 'brief.json', dict(journal=sha(path), seconds=0.1, completed=len(tasks)))
    result, _ = replay(tmp_path, 'brief', tasks, None)
    assert result['exploratory_concentration']['gsm8k'] == dict(
        distinct=4, largest_identical_group=2, repeated_wrong=2, largest_identical_wrong_group=2
    )


def test_exploratory_transition_counts_do_not_expose_answers():
    from tools.wording_report import transitions

    def row(i, correct=False, loop=False):
        return dict(
            id=str(i),
            source='gsm8k',
            text='private',
            tokens=1,
            metrics=dict(correct=correct, repetitive_cutoff=loop, short_misses=not correct and not loop),
        )

    fixed = [row(0, loop=True), row(1, True), row(2)]
    varied = [row(0), row(1, True), row(2, True)]
    result = transitions({s: (fixed, varied) for s in design.HELD})
    assert result['transitions']['repetitive_miss']['short_miss'] == 2
    assert len(result['new_joint_successes']) == 1
    assert result['new_joint_successes'][0]['frequency']['brief'] == dict(tokens=1, identical=3, incorrect=1)
    assert 'private' not in str(result)
