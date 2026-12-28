import json
import os
import time

import numpy as np
import pytest

from benchmark_eval.tasks import legacy_scorer
from screening import launch, worker
from screening.policy import layout, question, score
from screening.prepare import convert, pack, verify_inputs
from slm_perf.runtime import Monitor


def item(src, prompt, key, **extra):
    return dict(
        source=src,
        kind='legacy_proxy',
        prompt=prompt,
        reference=key,
        legacy=dict(source=src, prompt=prompt, answer=key, **extra),
    )


def test_numeric_labels_do_not_accept_letters_or_conflicting_text():
    task = item('arc', 'Test\n1. red\n2. green\n3. white\n4. blue', 'green')
    assert question(task, 'original') == task['prompt']
    assert question(task, 'revised').startswith(task['prompt'])
    for text in ['2', '2. green', 'green', 'Final answer: 2']:
        assert score(task, 'original', dict(text=text, tokens=1, stop='special_token'), None)['correct'] == 1
    for text in ['B', '2. red', '3', '2 and 3']:
        assert score(task, 'original', dict(text=text, tokens=1, stop='special_token'), None)['correct'] == 0
    with pytest.raises(ValueError):
        layout(dict(task, prompt='Test\n1. red\n2. green\n4. white\n3. blue'))


def test_medqa_layout_checks_metadata():
    t = item('medqa', 'Which?\nA. first\nB. second\n"', 'second\n"', choices=['first', 'second\n"'])
    assert score(t, 'revised', dict(text='B', tokens=1, stop='special_token'), None)['correct'] == 1
    assert t['legacy']['choices'][-1].endswith('"')
    with pytest.raises(ValueError):
        layout(dict(t, legacy=dict(choices=['first', 'second'])))


def test_packing_no_partial_records_or_padding_loss():
    raw = [1, 4, 8, 2, 7]
    changed = [1, 4, 2, 7]
    items = [(raw, changed), (raw, None)]
    assert pack(items, 'A', 2) == (raw * 2, [1] * 10, 0, 0)
    assert pack(items, 'C', 2) == (changed + raw, [1] * 9, 1, 0)
    assert pack(items, 'D', 2) == (changed + raw, [1, 1, 2, 1] + [1] * 5, 1, 0)
    assert pack([(raw, raw * 300)], 'D', 2) == (raw, [1] * 5, 0, 1)


def test_reject_invalid_variants():
    assert convert(dict(source='gsm8k', prompt='Compute', answer='#### 2.5'))[1] == '2.5'
    assert convert(dict(source='gsm8k', prompt='Compute', answer='#### 2 kg')) is None
    with pytest.raises(ValueError):
        convert(dict(source='boolq', prompt='Answer', answer='sometimes'))
    external = dict(source='apps', kind='external', prompt='Code')
    assert question(external, 'revised') == 'Code'
    assert (
        score(external, 'original', dict(text='x', tokens=1, stop='special_token'), legacy_scorer())[
            'unscored'
        ]
        == 1
    )


def test_fail_closed(tmp_path):
    with pytest.raises(ValueError):
        launch.supervise(tmp_path, 'bad', 10801)
    stop = tmp_path / 'STOP'
    stop.touch()
    assert not launch.unused(tmp_path)
    with pytest.raises(ValueError):
        verify_inputs({str(stop): 'wrong'})
    with pytest.raises(ValueError):
        launch.check(tmp_path, dict(deadline=time.time() + 5, end_monotonic=time.monotonic() + 5))
    stop.unlink()
    with pytest.raises(ValueError):
        launch.check(tmp_path, dict(deadline=time.time() + 5, end_monotonic=0))


def test_real_cpu_step_with_tiny_synthetic_model(tmp_path, saved_model, monkeypatch):
    folder, tok, model = saved_model
    mon = Monitor(tmp_path / 'timings')
    monkeypatch.setattr(worker, '_slm_perf', mon, raising=False)
    monkeypatch.setattr(worker, 'UPDATES', 2)
    monkeypatch.setattr(worker, 'checkpoint', lambda *args: folder / 'config.json')
    batch = np.ones((2, 4, 9), dtype=np.uint16)
    batch[0, :, 1::2] = 2
    batch[1, :, 2] = 2
    np.save(tmp_path / 'D.npy', batch)
    auth = dict(parent=os.getppid(), deadline=time.time() + 60, end_monotonic=time.monotonic() + 60)
    worker.train(tmp_path, 'D', auth, model, {}, folder / 'tokenizer.json')
    result = json.loads((tmp_path / 'D/trained.json').read_text())
    assert result['tokens'] == 32 and result['step'] == mon.steps == 2


def test_child_requires_lease(monkeypatch, tmp_path):
    monkeypatch.delenv(launch.FD_ENV, raising=False)
    with pytest.raises(ValueError, match='lease'):
        launch.child(tmp_path, 'A-train', 'bad')


def test_guardrails_are_source_macro_and_inclusive_at_one_point():
    from tools.screen_report import decision

    def summary(correct, loops, large, small):
        return dict(
            by_family={'mathematics': dict(correct=correct, repetitive_cutoff=loops, scored=128)},
            by_source={
                'a': dict(correct=large, scored=100),
                'b': dict(correct=small, scored=2),
                'math': dict(correct=correct, scored=128),
                'mbpp': dict(unscored=5),
            },
        )

    a = summary(5, 10, 50, 1)
    assert decision(a, summary(6, 9, 48, 1))['eligible_for_replication']
    for case in (summary(6, 9, 47, 1), summary(5, 9, 50, 1), summary(6, 10, 50, 1), summary(6, 9, 90, 0)):
        assert not decision(a, case)['eligible_for_replication']


def test_matched_outcomes_reject_missing_or_shifted_items():
    from tools.screen_report import pairs

    assert pairs([0, 1, 1, None], [1, 1, 0, None]) == dict(
        both_correct=1, control_only=1, candidate_only=1, both_missed=0, unscored=1
    )
    for invalid in ([0, 1], [1, 0, None, 1]):
        with pytest.raises(ValueError):
            pairs([0, 1, 1, None], invalid)


def test_weight_audit_detects_nonfinite_tensor(saved_model):
    from tools.screen_report import check_weights

    root, _, _ = saved_model
    path = root / 'checkpoint-0000007/model.safetensors'
    check_weights(path)
    with path.open('r+b') as handle:
        handle.seek(-4, 2)
        handle.write(np.float32(np.nan).tobytes())
    with pytest.raises(ValueError, match='Nonfinite'):
        check_weights(path)
