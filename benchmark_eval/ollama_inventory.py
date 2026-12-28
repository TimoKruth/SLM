"""Verify the supported local Qwen renderers and Ollama's nested GGUF manifests."""

import hashlib
import json
import re

NESTED = 'application/vnd.docker.distribution.manifest.v2+json'
QWEN4 = 'qwen4:35b-a3b-q4_K_M'


def validate_metadata(meta, settings):
    info = meta['model_info']
    family = meta.get('details', {}).get('family')
    if family == 'qwen35' and settings.model != QWEN4:
        return
    if family != 'qwen4exp' or settings.model != QWEN4:
        raise ValueError('Unsupported local tokenizer or model tag')
    if (
        meta.get('renderer') != 'qwen4'
        or meta.get('parser') != 'qwen4'
        or info.get('general.architecture') != family
        or info.get('tokenizer.ggml.model') != 'gpt2'
        or info.get('tokenizer.ggml.pre') != 'qwen4'
        or meta['details'].get('runner') != 'llamacpp'
        or 'completion' not in meta.get('capabilities', [])
        or not any(value is False for value in meta.get('thinking', {}).get('values', []))
        or settings.thinking
    ):
        raise ValueError('Expected the local non-thinking Qwen 4 text renderer and tokenizer')


def inventory_digests(home, inventory, outer_digest):
    """Return all required blobs and the content digest advertised by /api/tags."""
    blobs = {}
    content = []
    nested_digest = None
    for layer in [inventory['config'], *inventory['layers']]:
        digest = layer['digest']
        if not isinstance(digest, str) or not re.fullmatch(r'sha256:[0-9a-f]{64}', digest):
            raise ValueError('Invalid model blob digest')
        path = home / 'blobs' / digest.replace(':', '-')
        blobs[str(path)] = digest[7:]
        if layer.get('mediaType') == NESTED:
            if nested_digest or layer is inventory['config'] or not 0 < layer['size'] <= 1024**2:
                raise ValueError('Invalid nested model manifest')
            with path.open('rb') as stream:
                raw = stream.read(layer['size'] + 1)
            if len(raw) != layer['size'] or hashlib.sha256(raw).hexdigest() != digest[7:]:
                raise ValueError('Nested manifest digest mismatch')
            nested_digest = digest[7:]
            inner = json.loads(raw)
        elif layer is not inventory['config']:
            content.append(layer)
    if nested_digest and inner != dict(inventory, layers=content):
        raise ValueError('Nested manifest does not describe the selected model layers')
    return blobs, nested_digest or outer_digest


def check_runtime_metadata(captured, current):
    for key in (
        'model_info',
        'template',
        'system',
        'capabilities',
        'renderer',
        'parser',
        'thinking',
        'requires',
    ):
        if captured.get(key) != current.get(key):
            raise ValueError('Runtime metadata changed: ' + key)

    # Ollama serializes a parameter map in varying key order on each server start.
    # Preserve the order of repeated keys such as stop sequences.
    def params(meta):
        parsed = {}
        for line in meta.get('parameters', '').splitlines():
            if line.strip():
                key, value = line.split(maxsplit=1)
                parsed.setdefault(key, []).append(value)
        return parsed

    if params(captured) != params(current):
        raise ValueError('Runtime metadata changed: parameters')
