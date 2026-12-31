from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from fastcycle import field_weights as fw
from fastcycle import paired_audit, paired_engine
from fastcycle import study_weighting as study
from slm.model import LanguageModel, ModelConfig
from tools import cycle_health


def test_unseen_common_fallback_and_marker_isolation():
    mx.random.seed(18)
    net = LanguageModel(ModelConfig(vocab_size=16, dim=16, heads=2, layers=1, hidden=24))
    tok = SimpleNamespace(encode=lambda q: SimpleNamespace(ids=[int(x) for x in q]))
    counts = fw.frequencies(tok, ['112', '13'], 16)
    assert counts.tolist() == [0, 2, 1, 1] + [0] * 12
    w = fw.idf(counts, 2)
    assert w[0] == w[1] == w[4] == 0 and w[2] == w[3] > 0
    req = [('21', '122', '14'), ('31', '144', '133')]
    ordinary = fw.encode(net, tok, req)
    weighted = fw.encode(net, tok, req, mx.array(w))
    np.testing.assert_array_equal(np.array(weighted[:, 0]), np.array(ordinary[:, 0]))
    np.testing.assert_allclose(np.array(weighted[0, 1]), np.array(net.embedding.weight[2]), atol=1e-6)
    np.testing.assert_array_equal(np.array(weighted[0, 2]), np.array(ordinary[0, 2]))
    np.testing.assert_array_equal(np.array(weighted[1, 1]), np.array(ordinary[1, 1]))


def test_selector_identity_and_broadcasting():
    mx.random.seed(31)
    a = fw.selector(False, 16, 8)
    mx.random.seed(31)
    b = fw.selector(True, 16, 8)
    z = mx.random.normal((3, 4, 16))
    fields = mx.random.normal((3, 3, 16))
    for k in ('left', 'right', 'gate'):
        np.testing.assert_array_equal(np.array(a[k]), np.array(b[k]))
    b.right = a.right = mx.random.normal((8, 16))
    assert not np.array_equal(np.array(a(z, fields)), np.array(b(z, fields)))
    np.testing.assert_allclose(np.array(b(z[:, 0], fields)), np.array(b(z, fields)[:, 0]), atol=1e-5)


def test_paired_metrics_and_order():
    reader = cycle_health.reader(study.ROOT / '.agents/skills/read-training-status/scripts/status.py')
    assert study.END == study.RECIPE['cutoff'] and study.RECIPE['seconds'] == 7200
    assert reader.planned_updates(dict(module=study.__name__, recipe=study.RECIPE)) == 18432
    fits, metrics, pairs = {}, {}, {}
    for i, name in enumerate(study.ARMS):
        state = dict(phase=study.PHASE)
        reader.learning_progress(state, dict(arm=name, step=i * 384 + 1))
        assert state['training_tags']['arm'] == name
        reader.learning_progress(state, dict(stage='probe', completed=8, total=1152))
        assert state['evaluation_tags']['arm'] == 'all'
        seed, fold, rare, double = study.spec(name)
        assert seed == 311251 + i // 8 and study.key(name) == (fold if rare else None)
        win = rare and double
        fits[name] = dict(init=seed, gates=[[0.9, 0.1], [0.1, 0.9]])
        metrics[name] = {
            s: {k: dict(pairs=3 * win, other=int(not win)) for k in study.data.FORMS}
            for s in ('taught', 'omitted')
        }
        metrics[name]['training'] = dict(tokens=5)
        pairs[name] = [int(win)] * 3 + [0] * 45
    outcome = paired_audit.analyze(study, fits, metrics, pairs)
    assert outcome['promising'] and outcome['sign_probability'] == 0.03125 and outcome['median_change'] == 6
    pairs['both-a6'] = pairs['both-b6'] = [0] * 48
    assert not paired_audit.analyze(study, fits, metrics, pairs)['promising']


def test_shared_reloaded_paths_are_independent(tmp_path, monkeypatch):
    net = LanguageModel(ModelConfig(vocab_size=16, dim=16, heads=2, layers=1, hidden=24))
    req = [study.data.Request('2', '123', '345')] * 8
    monkeypatch.setattr(study, 'prompt', lambda tok, s: [2, 4, 5])
    tok = SimpleNamespace(encode=lambda q: SimpleNamespace(ids=[int(x) for x in q]), token_to_id=lambda _: 1)
    layers = {'base-a1': fw.selector(False, 16, 8), 'both-b1': fw.selector(True, 16, 8)}
    tables = {None: None, 'b': mx.array([0.0] + [0.4] * 15)}
    assert len(paired_engine.assess(study, net, tables, layers, tok, req, tmp_path, lambda: None)) == 64
