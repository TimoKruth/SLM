import os
import time
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from fastcycle import power_budget, scratch_data, scratch_launch, scratch_worker, study_scratch
from fastcycle.long_panel import grams
from fastcycle.retired_practice import Exclusions
from slm.artifacts import resolve_model, validate_weights
from tools.screen_report import read


def test_filters_whole_groups_before_drawing():
    stem = ' '.join(map(str, range(12)))
    rows = [
        dict(group=g, prompt=p, answer=a)
        for g, p, a in (
            ('a', 'safe sibling', ''),
            ('a', 'Retired', ''),
            ('b', 'q', stem),
            ('c', stem, ''),
            ('d', 'question about cats', ''),
            ('e', 'safe', ''),
        )
    ]
    denied = scratch_data.excluded(
        rows, (set(), {'retired'}, set()), set(grams(stem)), Exclusions([('practice', ['about cats'])])
    )
    assert denied == {'a', 'b', 'c', 'd', 'practice'}


def test_architecture_and_schedule():
    recipe = study_scratch.RECIPE
    c = recipe['model']
    d = c['dim']
    assert (
        d * (c['vocab_size'] + 1) + c['layers'] * (4 * d * d + 3 * d * c['hidden'] + 2 * d)
        == recipe['parameters']
        == 196648704
    )
    assert study_scratch.rate(0, 0) == pytest.approx(3e-6)
    assert study_scratch.rate(99, 0) == pytest.approx(3e-4)
    assert study_scratch.rate(900000, 400000000) == pytest.approx(3e-5)


def test_cutoff_on_either_clock(tmp_path, monkeypatch):
    end = time.time() + 900
    monkeypatch.setattr(scratch_worker, 'END', end)
    auth = dict(parent=os.getppid(), deadline=end, end_monotonic=time.monotonic() + 300)
    scratch_worker.boundary(tmp_path, auth)
    with pytest.raises(scratch_worker.Cutoff):
        scratch_worker.boundary(tmp_path, dict(auth, end_monotonic=time.monotonic() + 110))
    monkeypatch.setattr(scratch_worker, 'END', time.time() + 100)
    with pytest.raises(scratch_worker.Cutoff):
        scratch_worker.boundary(tmp_path, auth)
    (tmp_path / 'STOP').touch()
    with pytest.raises(ValueError):
        scratch_worker.boundary(tmp_path, auth)


def test_wait_never_launches_when_busy_or_discharging(monkeypatch, tmp_path):
    module = scratch_launch
    monkeypatch.setattr(module, 'RUN', tmp_path)
    monkeypatch.setattr(module, 'END', time.time() + 1000)
    monkeypatch.setattr(module, 'verify', lambda *args: None)
    readings = iter([(99, 0), (0, -20), (0, 0)])

    def sample(now):
        gpu, flow = next(readings)
        return dict(
            ac=True,
            percent=80,
            thermal='normal',
            normal=True,
            samples=6,
            seconds=280,
            continuous=True,
            delta_points=0,
            gpu_percent=gpu,
            flow_w=flow,
        )

    monkeypatch.setattr(module, 'sample', sample)
    monkeypatch.setattr(module.time, 'sleep', lambda delay: None)
    monkeypatch.setattr(module, 'GPULease', nullcontext)
    monkeypatch.setattr(module, 'admission', lambda: 0)
    monkeypatch.setattr(module.psutil, 'virtual_memory', lambda: SimpleNamespace(available=20 * 2**30))
    starts = []
    monkeypatch.setattr(module, 'supervise', lambda auth, lease: starts.append(auth))
    module.start('test')
    assert len(starts) == 1 and len((tmp_path / 'waiting.jsonl').read_text().splitlines()) == 2
    with pytest.raises(ValueError, match='Used attempt'):
        module.start('test')


def test_small_cpu_checkpoint_at_cutoff(tmp_path, monkeypatch):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from slm.model import LanguageModel, ModelConfig

    class Tiny:
        names = ['sample']
        weights = {'sample': 1.0}
        last_batch_source_tokens = {'sample': 16}
        rng = np.random.default_rng(42)

        def batch(self, size, name=None):
            x = self.rng.integers(0, 8, (size, 8), dtype=np.int32)
            return x, x, np.ones(x.shape, np.float32), np.ones(x.shape, np.float32)

    module = scratch_worker
    config = dict(dim=16, heads=2, layers=2, context=8, vocab_size=8, hidden=32)
    count = sum(v.size for _, v in tree_flatten(LanguageModel(ModelConfig(**config)).parameters()))
    monkeypatch.setitem(module.RECIPE, 'model', config)
    monkeypatch.setitem(module.RECIPE, 'parameters', count)
    monkeypatch.setattr(module, 'DATA', tmp_path)
    (tmp_path / 'tokenizer.json').write_text('{}')
    monkeypatch.setattr(module, 'sampler', lambda *args: Tiny())
    monkeypatch.setattr(power_budget, 'action', lambda *args, **kw: 'run')
    monkeypatch.setattr(power_budget, 'sample', lambda now: {})
    monkeypatch.setattr(
        module, 'Pacer', lambda *args, **kw: power_budget.Pacer(*args, read=lambda now: {}, **kw)
    )
    monkeypatch.setattr(mx, 'gpu', mx.cpu)
    for name in ('set_memory_limit', 'set_cache_limit'):
        monkeypatch.setattr(mx, name, lambda n: None)
    end = time.time() + 1800
    monkeypatch.setattr(module, 'END', end)
    auth = dict(parent=os.getppid(), deadline=end, end_monotonic=time.monotonic() + 1800, plan_sha256='test')

    def step(event):
        if event['step'] == 2:
            auth['end_monotonic'] = time.monotonic() + 119

    module.train(tmp_path, auth, SimpleNamespace(span=lambda label: nullcontext(), event=step))
    assert validate_weights(resolve_model(tmp_path)) == count
    folder = tmp_path / 'model' / 'checkpoint-0000002'
    assert read(folder / 'state.json')['sampler_state']
    assert read(tmp_path / 'results.json')['tokens'] == 32
    assert (folder / 'optimizer.npz').stat().st_size > 0
