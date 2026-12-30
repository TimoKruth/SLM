"""Numerical and routing tests for the shared decoder and discriminative heads."""

from collections import Counter

import numpy as np
import pytest

from fastcycle.study_joint import RECIPE, rate, schedule


@pytest.mark.parametrize(
    'text,limited,status',
    [('', False, 'empty'), ('  ', False, 'empty'), ('x', True, 'limited'), ('x', False, 'answered')],
)
def test_joint_cli_reports_empty_and_incomplete_without_changing_text(text, limited, status):
    from fastcycle.try_joint import describe

    raw = dict(text=text, limited=limited)
    assert describe(raw) == dict(raw, status=status)
    assert 'status' not in raw


def test_stratified_schedule():
    counts = RECIPE['updates']
    ids = schedule(counts, RECIPE['seed'])
    assert len(ids) == 27000
    np.testing.assert_array_equal(ids, schedule(counts, RECIPE['seed']))
    for block in ids.reshape(1000, -1):
        assert Counter(block) == {0: 9, 1: 12, 2: 6}
    assert 0 < rate(1) < rate(27000) < rate(500)
    with pytest.raises(ValueError):
        schedule({'task': 123}, 1)


def test_one_optimizer_across_compiled_tasks():
    import mlx.core as mx
    import mlx.optimizers as optim

    from fastcycle.joint_model import OBJECTIVES, JointModel
    from fastcycle.joint_worker import arguments, make_step
    from slm.model import ModelConfig

    model = JointModel(ModelConfig(vocab_size=16, dim=16, heads=2, layers=2, hidden=24), 1)
    ids = np.array([[1, 4, 7, 2, 8, 2, 0], [1, 4, 8, 2, 7, 9, 2]], dtype=np.uint16)
    labels = {
        'option': np.array([[0, 3, 5, -1], [1, 6, 3, -1]], dtype=np.int32),
        'span': np.array([[2, 2, 3, -1, -1], [3, 3, 3, 4, 4]], dtype=np.int32),
        'language': np.array([[0, 0, 1, 1, 0, 0, 0], [0, 0, 1, 1, 1, 0, 0]], dtype=np.uint16),
    }
    opt = optim.AdamW(learning_rate=1e-4, bias_correction=True)
    opt.init(model.trainable_parameters())
    steps = {k: make_step(model, opt, v) for k, v in OBJECTIVES.items()}
    w = [np.array(h.weight) for h in (model.span, model.option, model.backbone.embedding)]
    for i, task in enumerate(['span', 'language', 'option', 'span', 'option', 'language'], 1):
        args = arguments(task, ids, labels[task])
        loss, norm = steps[task](mx.array(1e-4), *map(mx.array, args))
        mx.eval(model.parameters(), opt.state, loss, norm)
        assert np.isfinite(loss.item()) and np.isfinite(norm.item()) and norm.item() > 0
        assert opt.state['step'].item() == i
    for before, h in zip(w, (model.span, model.option, model.backbone.embedding), strict=True):
        assert np.max(np.abs(before - np.asarray(h.weight))) > 0
    # The generation path must remain causal after discriminative updates.
    x = mx.array([[1, 4, 7, 2], [1, 4, 8, 2]])
    outputs = np.asarray(model.backbone(x))
    np.testing.assert_allclose(outputs[0, :2], outputs[1, :2], atol=1e-5)


def test_joint_inference_validates_both_heads():
    import time
    from types import SimpleNamespace

    from fastcycle.joint_inference import answer, validate
    from fastcycle.joint_model import JointModel
    from slm.model import ModelConfig

    class Tok:
        def encode(self, text):
            return SimpleNamespace(
                ids=[5 + (ord(c) % 10) for c in text], offsets=[(i, i + 1) for i in range(len(text))]
            )

    model = JointModel(ModelConfig(vocab_size=16, dim=16, heads=2, layers=2, hidden=24), 1)
    for prompt, kind in [
        ('Pick.\nA. three\nB. four', 'option'),
        ('Answer the question using the passage.\n\nPassage: abc\n\nQuestion: Which?', 'span'),
    ]:
        row = answer(model, Tok(), prompt, 64, time.time() + 10)
        assert row['method'] == kind
        validate(Tok(), prompt, row, 64, True)
        with pytest.raises(ValueError):
            validate(Tok(), prompt, dict(row, generated='replaced'), 64, True)


def test_replication_prompt_has_no_key_or_source():
    from fastcycle.replication_panel import SUFFIX, body_key, requests

    p = 'Read.\n\nPassage: Water.\n\nQuestion: Which?'
    a = requests([dict(prompt=p, source='a', answer='one', group='hidden')])
    b = requests([dict(prompt=p, source='b', answer='two')])
    assert a == b == [dict(id='0', source='internal', kind='external', prompt=p + SUFFIX)]
    assert body_key(p) == body_key(p.replace('Which?', 'Why?'))


def test_replication_key_requires_all_arms():
    from fastcycle.replication_report import unlock
    from fastcycle.study_replication import ARMS

    outputs = {k: [None] for k in ARMS}
    with pytest.raises(ValueError, match='Missing complete passes'):
        unlock({'references': {'qwen4': {}}}, outputs, {'coverage': {'items': 1}})
    outputs['direct'] = []
    with pytest.raises(ValueError, match='Missing complete passes'):
        unlock({'references': {}}, outputs, {'coverage': {'items': 1}})


def test_replication_interval_resamples_inside_each_source():
    from fastcycle.replication_report import interval

    rows = [dict(source=s) for s in ('a', 'a', 'a', 'b')]
    assert interval(rows, [0, 0, 0, 1], [1, 1, 1, 0]) == [50.0, 50.0]
    with pytest.raises(ValueError):
        interval(rows, [0], [1])


def test_joint_cli_rejects_mixed_and_control_inputs():
    import json

    from fastcycle.try_joint import questions

    prompts = questions(
        json.dumps(
            [{'question': 'Where?', 'passage': 'Home.'}, {'prompt': 'Pick', 'choices': ['first', 'last']}]
        )
    )
    assert prompts[0].endswith('Passage: Home.\n\nQuestion: Where?')
    assert prompts[1] == 'Pick\nA. first\nB. last'
    for row in [
        {'passage': '<answer>', 'question': 'Where?'},
        {'prompt': 'X', 'question': 'X'},
        {'prompt': 'X', 'choices': ['A', 'a']},
        {'passage': 'x', 'question': None},
    ]:
        with pytest.raises(ValueError):
            questions(json.dumps([row]))


def test_joint_batch_matches_serial_decisions():
    import time
    from types import SimpleNamespace

    from fastcycle.joint_batch import batch, chunks
    from fastcycle.joint_inference import answer
    from fastcycle.joint_model import JointModel
    from slm.model import ModelConfig

    class Tok:
        def encode(self, text):
            return SimpleNamespace(
                ids=[5 + ord(c) % 10 for c in text], offsets=[(i, i + 1) for i in range(len(text))]
            )

        def token_to_id(self, text):
            return 0

        def decode(self, ids):
            return ' '.join(map(str, ids))

    questions = [
        'Pick.\nA. red\nB. blue',
        'Answer the question using the passage.\n\nPassage: Water.\n\nQuestion: Which?',
        'Reply',
        'Pick the right option.\nA. one\nB. three\nC. two',
        'Answer the question using the passage.\n\nPassage: Black tea.\n\nQuestion: What type?',
        'Another question',
    ]
    tok = Tok()
    model = JointModel(ModelConfig(vocab_size=16, dim=16, heads=2, layers=2, hidden=24), 1)
    direct = [answer(model, tok, q, 8, time.time() + 10) for q in questions]
    actual = batch(model, tok, questions, lambda: None, limit=8)
    assert [(r['method'], r['text']) for r in actual] == [(r['method'], r['generated']) for r in direct]
    assert [len(g) for g in chunks([(0, [1] * n) for n in (3, 1, 1, 2)], 8, 4)] == [2, 1, 1]
    with pytest.raises(TimeoutError):

        def stop():
            raise TimeoutError

        batch(model, tok, questions, stop)


def test_equivalence_includes_limit_and_method():
    from fastcycle.study_joint_speed import compare

    serial = dict(generated='abc', method='causal', generated_tokens=3, stop_reason='special_token')
    batch = dict(text='abc', method='causal', tokens=3, limited=False)
    assert compare(serial, batch)
    for change in [dict(limited=True), dict(method='span'), dict(text='abcd'), dict(tokens=2)]:
        assert not compare(serial, dict(batch, **change))


@pytest.mark.parametrize('mode', ['fp16', 'int8', 'int4'])
def test_compact_round_trip_all_heads(tmp_path, mode):
    import mlx.core as mx

    from fastcycle.compact import convert, restore
    from fastcycle.joint_model import JointModel
    from slm.model import ModelConfig

    config = ModelConfig(vocab_size=64, dim=64, heads=2, layers=2, hidden=128)
    model = convert(JointModel(config, 1), mode)
    path = tmp_path / 'model.safetensors'
    model.save_weights(str(path))
    loaded = restore(config, 1, mode, path)
    from fastcycle.decoding import decode

    assert [len(row) for row in decode(loaded.backbone, [[1, 4, 8], [1, 4, 9, 10]], 5, lambda: None)] == [
        5,
        5,
    ]
    x = mx.array([[1, 4, 8, 2, 7, 2, 0]])

    def answers(m):
        return [m.backbone(x), m.read(x, mx.array([2])), m.rank(x, mx.array([[3, 5, -1]]))]

    for expected, actual in zip(answers(model), answers(loaded), strict=True):
        assert np.isfinite(np.asarray(actual)).all()
        np.testing.assert_array_equal(np.asarray(expected), np.asarray(actual))


def test_low_rank_changes_only_residuals(tmp_path):
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    from fastcycle.align_worker import sparse_loss
    from fastcycle.joint_worker import make_step
    from fastcycle.low_rank import attach, load, save
    from slm.model import LanguageModel, ModelConfig

    model = LanguageModel(ModelConfig(vocab_size=16, dim=16, heads=2, layers=2, hidden=24))
    ids = mx.array([[1, 4, 8, 2]])
    original = np.array(model(ids))
    assert attach(model, 1, 4) == 4 * (64 + 32 + 40)
    np.testing.assert_array_equal(original, np.asarray(model(ids)))
    frozen = {
        k: np.array(v) for k, v in tree_flatten(model.parameters()) if not k.endswith(('.left', '.right'))
    }
    opt = optim.AdamW(learning_rate=1e-3)
    opt.init(model.trainable_parameters())
    step = make_step(model, opt, sparse_loss)
    value, norm = step(mx.array(1e-3), ids, mx.array([2]), mx.array([9]), mx.array([1.0]))
    mx.eval(model.parameters(), opt.state, value, norm)
    assert np.isfinite(value.item()) and norm.item() > 0
    assert np.max(np.abs(original - np.asarray(model(ids)))) > 0
    for k, v in tree_flatten(model.parameters()):
        if k in frozen:
            np.testing.assert_array_equal(frozen[k], np.asarray(v))
    path = tmp_path / 'adapter.safetensors'
    save(model, path)
    load(model, path)
    assert len(mx.load(str(path))) == 6


def test_bundle_rejects_replaced_weights_and_wrong_precision(tmp_path, monkeypatch):
    from benchmark_eval.storage import sha, write
    from fastcycle import joint_artifact as a

    model = tmp_path / 'model.safetensors'
    tokenizer = tmp_path / 'tokenizer.json'
    model.write_bytes(b'fake')
    tokenizer.write_bytes(b'tok')
    meta = dict(config=a.CONFIG, size=4, weights=sha(model), precision='int8', tokenizer=sha(tokenizer))
    monkeypatch.setattr(a, 'manifest', lambda mode: meta)
    monkeypatch.setattr(a, 'load_tokenizer', lambda files: None)
    write(tmp_path / 'manifest.json', meta)
    assert a.bundled(tmp_path)[1] == 'int8'
    with pytest.raises(ValueError, match='precision'):
        a.bundled(tmp_path, 'fp32')
    model.write_bytes(b'edit')
    with pytest.raises(ValueError, match='integrity'):
        a.bundled(tmp_path)
    model.unlink()
    model.symlink_to(tokenizer)
    with pytest.raises(ValueError, match='regular'):
        a.bundled(tmp_path)


def test_no_export_outside_private_runs(tmp_path):
    from fastcycle.joint_artifact import export

    with pytest.raises(ValueError, match='private'):
        export('int8', tmp_path / 'outside')


def test_paired_shuffle_preserves_pairs_and_source_membership():
    from fastcycle.answer_alignment import DRAWS, distribution, paired_shuffle

    a = np.eye(2, dtype=int)
    assert distribution(a) == {'correct': 2, 'expected_if_shuffled': 1}
    zero = paired_shuffle({'a': [a, a], 'b': [np.ones((1, 1)), np.ones((1, 1))]})
    assert zero['observed_gain'] == 0 and zero['draws_ge_observed'] == DRAWS
    observed = paired_shuffle({'a': [np.zeros_like(a), a]})
    assert observed['observed_gain'] == 2 and 0.96 < observed['mean_shuffled_gain'] < 1.04
    with pytest.raises(ValueError):
        paired_shuffle({'a': [a, a[0]]})


@pytest.mark.parametrize('precision', ['fp32', 'int8'])
def test_residual_views_share_weights_and_leave_base_unchanged(precision):
    import mlx.core as mx

    from fastcycle.compact import convert
    from fastcycle.joint_model import JointModel
    from fastcycle.route_adapter import view
    from slm.model import ModelConfig

    model = convert(
        JointModel(ModelConfig(vocab_size=64, dim=64, heads=2, layers=2, hidden=128), 1), precision
    )
    ids = mx.array([[1, 4, 7, 2, 8, 2]])
    ends = mx.array([[3, 5]])
    original = model.backbone.blocks[-1].attn.qkv
    initial = np.asarray(model.rank(ids, ends))
    tensors = {}
    for name, i, o in [('attn.qkv', 64, 192), ('attn.out', 64, 64), ('down', 128, 64)]:
        tensors['blocks.1.' + name + '.left'] = 0.2 * mx.random.normal((i, 4))
        tensors['blocks.1.' + name + '.right'] = 0.2 * mx.random.normal((4, o))
    adapted = view(model, tensors, 1, 4)
    assert adapted.backbone.blocks[-1].attn.qkv.layer is original
    assert model.backbone.blocks[-1].attn.qkv is original
    assert adapted.backbone.blocks[0] is model.backbone.blocks[0]
    assert adapted.backbone.embedding is model.backbone.embedding
    assert not np.allclose(initial, np.asarray(adapted.rank(ids, ends)))
    np.testing.assert_array_equal(initial, np.asarray(model.rank(ids, ends)))
    with pytest.raises(ValueError, match='Unexpected'):
        view(model, dict(tensors, unknown=mx.array(0)), 1, 4)
    with pytest.raises(ValueError, match='Mismatched'):
        view(model, tensors, 1, 8)
    with pytest.raises(ValueError, match='Missing'):
        view(model, {}, 1, 4)


def test_deployment_audit_rejects_route_and_stop_drift():
    from fastcycle.study_composition import compare

    row = dict(method='span', generated='yes', generated_tokens=1, stop_reason='complete')
    assert compare([row], [row], set()) == {}
    with pytest.raises(ValueError, match='Route drift'):
        compare([row], [dict(row, method='causal')], {'span', 'causal'})
    with pytest.raises(ValueError, match='Unintended'):
        compare([row], [dict(row, stop_reason='token_limit')], {'causal'})
    assert compare([row], [dict(row, generated='no')], {'span'}) == {'span': 1}


def test_deployment_has_distinct_read_rank_generate_views(tmp_path):
    import mlx.core as mx

    from benchmark_eval.storage import sha
    from fastcycle.joint_model import JointModel
    from fastcycle.route_adapter import compose
    from slm.model import ModelConfig

    model = JointModel(ModelConfig(vocab_size=16, dim=16, heads=2, layers=6, hidden=24), 4)

    def adapter(depth):
        path = tmp_path / f'{depth}.safetensors'
        data = {}
        for i in range(6 - depth, 6):
            for name, a, b in [('attn.qkv', 16, 48), ('attn.out', 16, 16), ('down', 24, 16)]:
                data[f'blocks.{i}.{name}.left'] = mx.random.normal((a, 16)) * 0.1
                data[f'blocks.{i}.{name}.right'] = mx.random.normal((16, b)) * 0.1
        mx.save_safetensors(str(path), data)
        return path, sha(path)

    short, choice = adapter(6), adapter(4)
    first = compose(model, short)
    both = compose(model, short, choice)
    x = mx.array([[1, 4, 7, 2, 8, 2]])
    ends = mx.array([[3, 5]])
    starts = mx.array([2])
    np.testing.assert_array_equal(np.asarray(first.read(x, starts)), np.asarray(both.read(x, starts)))
    np.testing.assert_array_equal(np.asarray(first.rank(x, ends)), np.asarray(model.rank(x, ends)))
    np.testing.assert_array_equal(np.asarray(first.backbone(x)), np.asarray(both.backbone(x)))
    assert not np.allclose(np.asarray(first.rank(x, ends)), np.asarray(both.rank(x, ends)))
    assert not np.allclose(np.asarray(first.backbone(x)), np.asarray(model.backbone(x)))
    with pytest.raises(ValueError, match='integrity'):
        compose(model, (short[0], choice[1]))


def test_explicit_request_contract_and_window_limit():
    import json
    from types import SimpleNamespace

    from fastcycle.try_joint import requests_from, verify_routes

    data = json.dumps([{'prompt': 'Hello'}] * 9)
    with pytest.raises(ValueError):
        requests_from(data)
    assert len(requests_from(data, 128)) == 9
    for message in [
        '[{"prompt":"A","prompt":"B"}]',
        json.dumps([{'prompt': 'A\x00Z'}]),
        json.dumps([{'question': 'A\rB', 'passage': 'Context'}]),
        json.dumps([{'prompt': '\ud800'}]),
    ]:
        with pytest.raises(ValueError):
            requests_from(message)
    tok = SimpleNamespace(encode=lambda text: SimpleNamespace(ids=[1] * 1024, offsets=[]))
    for example in [
        {'passage': 'Too long', 'question': 'Where?'},
        {'prompt': 'Too long', 'choices': ['foo', 'bar']},
    ]:
        with pytest.raises(ValueError, match='does not fit'):
            verify_routes(tok, requests_from(json.dumps([example])))


def test_compact_adapter_package_verify_stop_and_tamper(tmp_path, monkeypatch):
    from benchmark_eval.storage import sha, write
    from fastcycle import joint_artifact as a
    from slm.artifacts import ModelFiles

    monkeypatch.setattr(a, 'ROOT', tmp_path)
    monkeypatch.setattr(a, 'load_tokenizer', lambda files: None)
    t = tmp_path / 't'
    t.write_bytes(b'vocab')
    w = tmp_path / 'w'
    w.write_bytes(b'weights')
    folder = tmp_path / 'runs/fallback-2026-12-30'
    (folder / 'adapter').mkdir(parents=True)
    path = folder / 'adapter/adapter.safetensors'
    path.write_bytes(b'residual')
    write(folder / 'status.json', dict(status='completed'))
    monkeypatch.setitem(a.ADAPTERS, 'short', ('fallback', sha(path)))
    monkeypatch.setattr(
        a,
        'manifest',
        lambda mode: dict(precision=mode, size=7, config=a.CONFIG, weights=sha(w), tokenizer=sha(t)),
    )
    monkeypatch.setattr(a, 'local', lambda mode: ModelFiles(tmp_path, w, a.CONFIG, t))
    bundle = tmp_path / 'runs/private'
    a.export('int8', bundle, 'short')
    assert set(p.name for p in bundle.iterdir()) == {
        'manifest.json',
        'model.safetensors',
        'tokenizer.json',
        'short.safetensors',
    }
    assert a.bundled(bundle)[2] == [(bundle / 'short.safetensors', sha(path))]
    assert a.verify(bundle) == dict(
        verified=True,
        precision='int8',
        adapters=['short'],
        bytes=sum(p.stat().st_size for p in bundle.iterdir()),
        inference_started=False,
    )
    with pytest.raises(FileExistsError):
        a.export('int8', bundle, 'short')
    with pytest.raises(ValueError, match='adapter mismatch'):
        a.bundled(bundle, profile='none')
    with pytest.raises(ValueError, match='require'):
        a.package('int4', 'short')
    (bundle / 'STOP').touch()
    with pytest.raises(ValueError, match='stopped'):
        a.bundled(bundle)
    (bundle / 'STOP').unlink()
    (bundle / 'short.safetensors').write_bytes(b'damaged')
    with pytest.raises(ValueError, match='integrity'):
        a.bundled(bundle)


@pytest.mark.parametrize('mode', ['int4', 'int8'])
def test_cpu_expansion_uses_dequantized_tied_weights_for_all_routes(mode):
    import mlx.core as mx
    import mlx.nn as nn

    from fastcycle.compact import convert
    from fastcycle.cpu_weights import expand
    from fastcycle.joint_model import JointModel
    from slm.model import ModelConfig

    model = convert(JointModel(ModelConfig(vocab_size=64, dim=64, heads=2, layers=2, hidden=128), 1), mode)
    ids = mx.array([[1, 4, 7, 2, 8, 2, 0]])

    def answers():
        return [
            np.array(x)
            for x in (
                model.backbone(ids),
                model.rank(ids, mx.array([[3, 5, -1]])),
                model.read(ids, mx.array([2])),
            )
        ]

    before = answers()
    old = model.backbone.embedding

    def stop():
        raise TimeoutError

    with pytest.raises(TimeoutError):
        expand(model, stop)
    assert model.backbone.embedding is old
    expand(model, lambda: None)
    assert isinstance(model.backbone.embedding, nn.Embedding)
    np.testing.assert_array_equal(np.array(old(ids)), np.array(model.backbone.embedding(ids)))
    for a, b in zip(before, answers(), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=2e-5)
    with pytest.raises(ValueError, match='fully quantized'):
        expand(model, lambda: None)
