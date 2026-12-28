"""Use the production plan builder with miniature, private-data-free inputs."""

import json

import pytest

from benchmark_eval.prepare import prepare
from benchmark_eval.settings import Settings


@pytest.fixture
def make_plan(tmp_path, saved_model):
    def make(tasks, ollama=False):
        suite = tmp_path / 'suite.json'
        suite.write_text(json.dumps(tasks))
        profile = tmp_path / 'profile.json'
        run = tmp_path / 'run'
        if ollama:
            settings = Settings(backend='ollama', model='toy:latest', context_tokens=32768)
            manifest = tmp_path / 'manifests/registry.ollama.ai/library/toy/latest'
            manifest.parent.mkdir(parents=True)
            manifest.write_text(json.dumps(dict(config={'digest': 'sha256:' + '0' * 64}, layers=[])))
            meta = tmp_path / 'metadata.json'
            meta.write_text(
                json.dumps(dict(model_info={'toy.context_length': 32768}, details={'family': 'qwen35'}))
            )
            options = dict(metadata=meta, ollama_models=tmp_path, ollama_binary=tmp_path / 'binary')
            options['ollama_binary'].touch()
        else:
            settings = Settings(
                backend='slm',
                context_tokens=64,
                task_seconds=1,
                context_policy='use_remaining',
                max_output_tokens=8,
                min_output_tokens=1,
            )
            model = saved_model[0]
            options = dict(model_dir=model, checkpoint=model / 'checkpoint-0000007/model.safetensors')
        profile.write_text(json.dumps(settings.to_dict()))
        info = prepare(profile, suite, run, **options)
        return run, info['plan_sha256']

    return make
