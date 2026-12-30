"""Small public CPU tests for the longer paired campaign."""

from collections import Counter

import numpy as np
import pytest

from fastcycle.long_data import schedule
from fastcycle.long_panel import grams, question
from fastcycle.long_worker import margin_loss
from fastcycle.study_long import ARMS, advantage, rate


def test_each_block_and_pair_are_matched():
    for k in ('1', '2'):
        seed, large = ARMS['large' + k]
        other, small = ARMS['small' + k]
        assert large == 26 and small == 12 and seed == other
        order = schedule(seed, 1800)
        assert order == schedule(other, 1800)
        for i in range(0, 1800, 20):
            assert Counter(order[i : i + 20]) == dict(option=14, span=3, language=3)
    assert schedule(1, 1800) != schedule(2, 1800)
    assert 0 < rate(1) < rate(1800) < rate(100)
    with pytest.raises(ValueError):
        schedule(1, 21)


def test_hard_rival_ignores_padding_and_preserves_gradient():
    import mlx.core as mx
    import mlx.optimizers as optim

    from fastcycle.depth_worker import expand
    from fastcycle.joint_model import JointModel
    from fastcycle.joint_worker import make_step
    from slm.model import ModelConfig

    model = JointModel(ModelConfig(vocab_size=16, dim=16, heads=2, layers=2, hidden=24), 1)
    expand(model, 4)
    ids = mx.array([[1, 2, 3, 4, 5, 6, 0], [1, 2, 3, 4, 8, 7, 0]])
    labels = mx.array([[0, 3, 5, -1], [1, 3, 5, -1]])
    logits = np.array(model.rank(ids, labels[:, 1:]))[:, :2]
    diff = logits[[0, 1], [1, 0]] - logits[[0, 1], [0, 1]]
    expected = np.mean(np.logaddexp(0, diff) + 0.25 * np.maximum(0, 0.5 + diff))
    opt = optim.AdamW(learning_rate=1e-4, bias_correction=True)
    opt.init(model.trainable_parameters())
    step = make_step(model, opt, margin_loss)
    before = np.array(model.backbone.blocks[1].down.weight)
    loss, norm = step(mx.array(1e-4), ids, labels)
    mx.eval(loss, norm, model.parameters(), opt.state)
    assert abs(loss.item() - expected) < 1e-5 and norm.item() > 0
    assert np.any(before != np.array(model.backbone.blocks[1].down.weight))


def test_external_stems_and_question_rendering_ignore_answers():
    row = dict(question='Which?', choices=['one', 'two', 'three', 'four'])
    assert question(dict(row, answer=0)) == question(dict(row, answer=3))
    assert question(dict(row, choices=['A', 'b', 'B', 'c'])) is None
    s = 'one two three four five six seven eight nine ten eleven twelve'
    assert set(grams('Intro: ' + s + '!')) & set(grams(s.upper()))
    assert not list(grams('too short'))


def test_size_claim_needs_both_seeds_and_retained_reading():
    dev = dict(
        metrics={
            k: dict(by_route={'option': dict(correct=8), 'span': dict(correct=4)})
            for k in ('start', 'large1', 'large2')
        }
    )
    test = dict(paired={f'large{i}_vs_small{i}': dict(interval_pp=[0.1, 1]) for i in (1, 2)})
    assert advantage(dev, test)
    test['paired']['large2_vs_small2']['interval_pp'][0] = 0
    assert not advantage(dev, test)
    test['paired']['large2_vs_small2']['interval_pp'][0] = 0.1
    dev['metrics']['large1']['by_route']['span']['correct'] = 3
    assert not advantage(dev, test)


def test_reversed_choices_keep_their_coordinates():
    from types import SimpleNamespace

    import mlx.core as mx

    from fastcycle.long_worker import test_choices

    class Encoder:
        def encode(self, text):
            return SimpleNamespace(ids=[5 + len(text), 2])

    class Network:
        def rank(self, ids, ends):
            return mx.take_along_axis(ids, mx.maximum(ends - 1, 0), axis=1).astype(mx.float32)

    prompts = [question(dict(question='Choose.', choices=['x', 'yy', 'zzzzz', 'ww'])) for _ in range(10)]
    # Use distinct texts of unequal lengths to expose any order mismatch.
    scores = test_choices(Network(), Encoder(), prompts, lambda: None, lambda _: None)
    assert scores.shape == (10, 2, 4)
    np.testing.assert_array_equal(scores[:, 0], scores[:, 1])
    assert (scores.argmax(axis=2) == 2).all()


def test_training_stream_does_not_mutate_shared_pools(tmp_path, monkeypatch):
    from fastcycle import long_data
    from fastcycle.options import Encoded

    monkeypatch.setattr(long_data, 'ROUTES', dict(option=['arc'], span=['squad'], language=['triviaqa']))
    pool = dict(
        option={('arc', 128): [(Encoded([1, 4], [[7, 2], [8, 2]]), 0, 'group', 'choice')]},
        span={('squad', 256): [([1, 2, 3, 4], [2, 2, 3], 'g', 'reading')]},
        language={('triviaqa', 192): [([1, 4, 8, 2], [0, 0, 1, 1], 'knowledge', 'question')]},
    )
    for seed in (30, 31, 30):
        counts = long_data.build(tmp_path, pool, seed, 20)
        assert counts['option']['draws'] == 84 and counts['option']['groups'] == 1
        assert counts['span']['draws'] == 9 and counts['language']['draws'] == 12
        for task, x, y, n, t in long_data.batches(tmp_path, seed, 20):
            if task == 'option':
                assert np.all(x[np.arange(len(y)), y[:, 1] - 1] == 7)
            elif task == 'language':
                assert t == 8 and n == 12
            else:
                assert t == 6 and n == 12
    assert pool['option']['arc', 128][0][0].prefix == [1, 4]


def test_incomplete_passes_cannot_open_external_labels(tmp_path, monkeypatch):
    from benchmark_eval.storage import sha, write
    from fastcycle import study_long as study

    results = {name: dict(weights=name) for name in study.ARMS}
    write(tmp_path / 'training.json', results)
    write(tmp_path / 'plan.json', {})
    lock = tmp_path / 'endpoints.json'
    write(
        lock,
        dict(
            training=sha(tmp_path / 'training.json'),
            plan=sha(tmp_path / 'plan.json'),
            base=study.gap.BASE,
            weights={name: name for name in study.ARMS},
            locked=12,
        ),
    )
    write(tmp_path / 'external.json', dict(lock=sha(lock), arms={'start': {}}))

    def fail(_):
        pytest.fail('Scoring started before all passes were checked')

    monkeypatch.setattr(study, 'unlock', fail)
    with pytest.raises(ValueError, match='Endpoint lock drift'):
        study.report(
            tmp_path,
            dict(coverage=dict(external=dict(items=768))),
            dict(long197=dict(observed_training_steps=7200)),
        )


def test_norm_diagnostics_use_preclip_threshold():
    from tools.long_choices import gradient_summary

    rows = [dict(task=k, norm=n) for k in ('option', 'span', 'language') for n in (0.5, 1.0, 2.0)]
    assert gradient_summary(rows)['option'] == dict(steps=3, above_one=1, median=1)
    rows[0]['norm'] = float('nan')
    with pytest.raises(ValueError):
        gradient_summary(rows)


def test_published_campaign_rejects_counter_and_pair_drift():
    import json

    from tools.long_evidence import REPORTS, check, check_choices

    data = json.loads((REPORTS / 'aggregate.json').read_bytes())
    choices = json.loads((REPORTS / 'choices.json').read_bytes())
    check(data)
    check_choices(data, choices)
    choices['models']['large1']['total']['wins'] += 1
    with pytest.raises(ValueError, match='Invalid choice changes'):
        check_choices(data, choices)
    data['external']['paired']['large2_vs_small2']['control_only'] += 1
    with pytest.raises(ValueError, match='pairs'):
        check(data)
