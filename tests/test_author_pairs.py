from types import SimpleNamespace

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import pytest

from fastcycle import author_data as data
from fastcycle import author_head as head
from fastcycle import study_authors as study
from fastcycle.joint_worker import make_step
from fastcycle.prompt_readout import loss
from slm.model import LanguageModel, ModelConfig


def rows():
    return [
        dict(
            group=str(i),
            kind='author',
            questions=[f'Who wrote work number {i}?', f'Name author {i}', f'Writer of book {i}?'],
            answer=f'Name{i}',
        )
        for i in range(192)
    ]


def test_disjoint_partners_and_marker_symmetry():
    facts = data.select(rows())[:96]
    assert len({tuple(sorted(pair)) for k in range(3) for pair in data.matching(k)}) == 144
    train = list(data.training(facts))
    assert len(train) == 384
    assert {q for q, _, _ in data.cases(facts, 'seen')} <= set(q for q, _ in train)
    for form in ('new', 'changed'):
        records = list(data.cases(facts, form))
        assert not {r for r, _, _ in records} & {q for q, _ in train}
        for i in range(0, 192, 4):
            chunk = records[i : i + 4]
            assert [r.marker for r, _, _ in chunk] == ['A', 'B', 'A', 'B']
            assert chunk[0][0].a == chunk[2][0].b
            assert chunk[0][1] != chunk[2][1]
            assert sorted(chunk[0][0].text().split()) == sorted(chunk[2][0].text().split())


def test_select_excludes_aliases_and_answer_in_unrelated_question():
    facts = rows()
    facts[0]['questions'][0] = 'Who wrote a work by Name42?'
    with pytest.raises(ValueError):
        data.select(facts)
    facts = rows()
    facts[0]['answer'] = 'NAME42!'
    with pytest.raises(ValueError):
        data.select(facts)


def test_scoring_preserves_pairs_and_cutoffs():
    facts = rows()[:96]
    responses = [
        dict(generated=facts[t]['answer'], stop_reason='complete', generated_tokens=3, method='causal')
        for _, t, _ in data.cases(facts, 'new')
    ]
    responses[0].update(stop_reason='token_limit', generated_tokens=16)
    responses[1]['generated'] = responses[2]['generated']
    totals, complete = data.score(responses, facts, 'new')
    assert totals == dict(tasks=192, correct=190, other=1, cutoffs=1, pairs=47)
    assert complete == [0] + [1] * 47


@pytest.mark.parametrize('learned', [True, False])
def test_gate_receives_only_visible_fields_and_updates(learned):
    mx.random.seed(19)
    net = LanguageModel(ModelConfig(vocab_size=32, dim=16, heads=2, layers=1, hidden=24))
    net.freeze()
    tok = SimpleNamespace(encode=lambda q: SimpleNamespace(ids=[ord(t) % 30 + 1 for t in q]))
    qs = [data.Request(m, 'First?', 'Second?') for m in 'AB']
    fields = head.encode_fields(net, tok, qs)
    np.testing.assert_array_equal(np.array(fields[0, 1:]), np.array(fields[1, 1:]))
    layer = head.Selector(learned, 16, 8)
    np.testing.assert_allclose(np.array(layer.weights(fields[:, 0])), 0.5)
    opt = optim.AdamW(learning_rate=0.003)
    opt.init(layer.trainable_parameters())
    step = make_step(layer, opt, lambda m, *args: loss(m, net.embedding, *args))
    state = mx.random.normal((2, 2, 16))
    for _ in range(3):
        value, norm = step(mx.array(0.003), state, fields, mx.array([[3, 5], [6, 5]]), mx.full((2, 2), 0.5))
        mx.eval(value, norm, layer.parameters(), opt.state)
        assert np.isfinite(value.item())
    assert bool(np.any(np.array(layer.weights(fields[:, 0])) != 0.5)) == learned
    assert len(head.generate(net, tok, layer, qs, [[1, 4], [1, 5, 2]], lambda: None, {2, 3})) == 2


def test_both_seeds_gate_and_swapped_owners():
    dummy = dict(correct=8, other=2, cutoffs=0, pairs=0, tasks=192)
    scores = {
        name: {side: {form: dummy.copy() for form in data.FORMS} for side in ['taught', 'omitted']}
        for name in study.ARMS
    }
    success = {name: [0] * 48 for name in study.ARMS}
    for k in success:
        if k.startswith('learned'):
            success[k][:8] = [1] * 8
            scores[k]['taught']['changed'].update(pairs=8, other=1)
    assert study.analyze(scores, success)['promising']
    scores['learned-b2']['taught']['changed']['other'] = 4
    assert not study.analyze(scores, success)['promising']


def test_reader_recognizes_each_training_and_probe_arm():
    from tools import cycle_health

    reader = cycle_health.reader(study.ROOT / '.agents/skills/read-training-status/scripts/status.py')
    assert reader.planned_updates(dict(module=study.__name__, recipe=study.RECIPE)) == 3072
    for i, name in enumerate(study.ARMS):
        state = dict(phase='authors')
        reader.learning_progress(state, dict(arm=name, step=i * 384 + 1))
        assert state['training_tags']['arm'] == name
        reader.learning_progress(state, dict(arm=name, stage='probe', completed=8, total=1152))
        assert state['evaluation_tags']['arm'] == name
