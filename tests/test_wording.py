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
