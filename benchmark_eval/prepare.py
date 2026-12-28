"""Prepare a new immutable evaluation plan without loading a model or starting inference."""

import argparse
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from slm.artifacts import load_tokenizer, resolve_model, validate_weights

from .settings import Settings
from .storage import sha, write, write_text
from .tasks import input_text, load_tasks

ROOT = Path(__file__).resolve().parents[1]


def build_plan(
    profile,
    suite,
    model_dir=None,
    checkpoint=None,
    metadata=None,
    ollama_binary='/Applications/Ollama.app/Contents/Resources/ollama',
    ollama_models=None,
    check=None,
):
    def pin(path):
        return sha(path, check=check)

    profile = Path(profile).resolve()
    suite = Path(suite).resolve()
    inputs = {str(path): pin(path) for path in (profile, suite)}
    settings = Settings.load(profile)
    tasks = load_tasks(suite)
    for folder in ['benchmark_eval', 'slm', 'slm_perf', 'benchmark_expansion']:
        for path in (ROOT / folder).glob('*.py'):
            inputs[str(path)] = pin(path)
    for name in ('run_defaults.json', 'pyproject.toml', 'uv.lock'):
        inputs[str(ROOT / name)] = pin(ROOT / name)
    plan = dict(
        version=2,
        profile=str(profile),
        settings=settings.to_dict(),
        suite=str(Path(suite).resolve()),
        inputs=inputs,
        tasks=len(tasks),
        source_counts=dict(Counter(t['source'] for t in tasks)),
        official_artificial_analysis_score=False,
        started=False,
        note='Changed answer contracts; results are a new protocol, not comparable to historical scores.',
    )
    if settings.backend == 'slm':
        if model_dir is None or checkpoint is None:
            raise ValueError('SLM requires explicit --model-dir and --checkpoint')
        model_dir = Path(model_dir).resolve()
        config_path = model_dir / 'config.json'
        config = json.loads(config_path.read_text())
        if settings.context_tokens != config['model']['context']:
            raise ValueError(
                'Context must equal the checkpoint training configuration; no inference-only context extension'
            )
        checkpoint = Path(checkpoint)
        checkpoint = checkpoint.parent.parent.resolve() / checkpoint.parent.name / checkpoint.name
        files = resolve_model(model_dir, checkpoint.parent.name)
        if model_dir != files.directory or checkpoint != files.weights:
            raise ValueError('Checkpoint must belong to the selected model directory')
        for path in files.inputs:
            inputs[str(path)] = pin(path)
        validate_weights(files)
        tok = load_tokenizer(files)
        allocations = [
            settings.allocation(len(tok.encode('<bos><question>\n' + input_text(t) + '\n<answer>\n').ids))
            for t in tasks
        ]
        plan.update(
            model_dir=str(model_dir),
            checkpoint=str(checkpoint),
            preflight=dict(
                token_count_method='exact SLM tokenizer including contract/wrapper',
                supported=sum(a['supported'] for a in allocations),
                rejected=sum(not a['supported'] for a in allocations),
                output_reduced=sum(a['output_reduced_by_context'] for a in allocations),
                minimum_output_tokens=min(a['effective_output_tokens'] for a in allocations),
                maximum_output_tokens=max(a['effective_output_tokens'] for a in allocations),
            ),
        )
    else:
        if metadata is None:
            raise ValueError('Ollama requires captured --metadata from /api/show (no model loading needed)')
        meta = json.loads(Path(metadata).read_text())
        if not isinstance(meta, dict) or not isinstance(meta.get('model_info'), dict):
            raise ValueError('Missing Ollama model_info metadata')
        contexts = [v for k, v in meta['model_info'].items() if k.endswith('.context_length')]
        if not contexts or settings.context_tokens > min(contexts):
            raise ValueError('Requested context exceeds local model metadata')
        # Byte-fallback tokenizers: conservative input allowance, with template safety margin.
        # Unsupported models must get a dedicated exact-tokenizer adapter.
        if meta.get('details', {}).get('family') != 'qwen35':
            raise ValueError('Only the audited local qwen35 tokenizer/template family is supported')
        overhead = len(meta.get('template', '').encode()) + len(meta.get('system', '').encode()) + 4096
        allocations = [settings.allocation(len(input_text(t).encode()) + overhead) for t in tasks]
        home = Path(ollama_models or Path.home() / '.ollama/models').resolve()
        tag = settings.model
        namespace, name = tag.rsplit('/', 1) if '/' in tag else ('library', tag)
        name, version = name.rsplit(':', 1) if ':' in name else (name, 'latest')
        manifest = home / 'manifests/registry.ollama.ai' / namespace / name / version
        manifest = manifest.resolve()
        if not manifest.is_relative_to(home):
            raise ValueError('Model path outside Ollama model directory')
        inventory = json.loads(manifest.read_text())
        blobs = {}
        for layer in [inventory['config'], *inventory['layers']]:
            digest = layer['digest']
            if not isinstance(digest, str) or not re.fullmatch(r'sha256:[0-9a-f]{64}', digest):
                raise ValueError('Invalid model blob digest')
            blobs[str(home / 'blobs' / digest.replace(':', '-'))] = digest[7:]
        binary = Path(ollama_binary).resolve()
        for path in [Path(metadata).resolve(), manifest, binary]:
            inputs[str(path)] = pin(path)
        plan.update(
            ollama_binary=str(binary),
            ollama_models=str(home),
            model_blobs=blobs,
            model_manifest_sha256=inputs[str(manifest)],
            metadata=str(Path(metadata).resolve()),
            prompt_overhead_bound=overhead,
            preflight=dict(
                token_count_method='conservative UTF-8 byte bound plus template and 4096-token reserve; checked against runtime counts',
                supported=sum(a['supported'] for a in allocations),
                rejected=sum(not a['supported'] for a in allocations),
                output_reduced=sum(a['output_reduced_by_context'] for a in allocations),
            ),
        )
    return plan, tasks


def verify_plan(plan, check=None):
    # Re-derive every dependency, allocation and denominator from the named
    # artifacts. A partial manifest must never silently omit code or weights.
    if plan.get('version') != 2:
        raise ValueError('Unsupported plan version. Prepare a new evaluation directory')
    keys = ('profile', 'suite', 'model_dir', 'checkpoint', 'metadata', 'ollama_binary', 'ollama_models')
    rebuilt, tasks = build_plan(**{key: plan[key] for key in keys if key in plan}, check=check)
    expected = {key: value for key, value in plan.items() if key != 'created'}
    if json.dumps(rebuilt, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError('Frozen input mismatch or inconsistent evaluation plan')
    return tasks


def prepare(
    profile,
    suite,
    output,
    model_dir=None,
    checkpoint=None,
    metadata=None,
    ollama_binary='/Applications/Ollama.app/Contents/Resources/ollama',
    ollama_models=None,
):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('Use a new plan directory. Historical results are immutable')
    plan, tasks = build_plan(profile, suite, model_dir, checkpoint, metadata, ollama_binary, ollama_models)
    plan['created'] = datetime.now().astimezone().isoformat()
    output.mkdir(parents=True, mode=0o700)
    write(output / 'plan.json', plan)
    write_text(
        output / 'PREPARED.txt',
        'Preparation only. Explicit --start, plan hash and wall budget required. No inference started.\n',
    )
    return dict(plan_sha256=sha(output / 'plan.json'), **plan['preflight'], tasks=len(tasks), started=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['profile', 'suite', 'output']:
        p.add_argument('--' + name, required=True)
    for name in ['model-dir', 'checkpoint', 'metadata', 'ollama-binary', 'ollama-models']:
        p.add_argument('--' + name)
    a = vars(p.parse_args())
    if a['ollama_binary'] is None:
        del a['ollama_binary']
    try:
        result = prepare(**a)
    except (ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
        p.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
