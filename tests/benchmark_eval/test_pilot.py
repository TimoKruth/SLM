import hashlib
import json

import pytest

from benchmark_eval.ollama_inventory import (
    NESTED,
    QWEN4,
    check_runtime_metadata,
    inventory_digests,
    validate_metadata,
)
from benchmark_eval.pilot import select
from benchmark_eval.settings import Settings


def test_pilot_is_reference_blind_stable_and_interleaved():
    families = {'a': 'large', 'b': 'large', 'c': 'small'}
    rows = [dict(source=s, id=str(i), reference='A') for s in families for i in range(5)]
    first = select(rows, families)
    second = select([dict(t, reference='B') for t in reversed(rows)], families)
    assert [(t['source'], t['id']) for t in first] == [(t['source'], t['id']) for t in second]
    assert sorted(t['source'] for t in first) == ['a', 'b', 'c', 'c']
    assert len({families[t['source']] for t in first[:2]}) == 2
    assert len({(t['source'], t['id']) for t in first}) == 4


def test_nested_digest_is_bound_to_matching_model_layers(tmp_path):
    (tmp_path / 'blobs').mkdir()
    model = {'digest': 'sha256:' + '1' * 64}
    manifest = dict(config={'digest': 'sha256:' + '2' * 64}, layers=[model])
    raw = json.dumps(manifest).encode()
    digest = hashlib.sha256(raw).hexdigest()
    path = tmp_path / 'blobs' / ('sha256-' + digest)
    path.write_bytes(raw)
    nested = dict(mediaType=NESTED, size=len(raw), digest='sha256:' + digest)
    outer = dict(manifest, layers=[model, nested])
    blobs, runtime = inventory_digests(tmp_path, outer, 'outer')
    assert runtime == digest and blobs[str(path)] == digest and len(blobs) == 3
    assert inventory_digests(tmp_path, manifest, 'outer')[1] == 'outer'
    with pytest.raises(ValueError, match='selected model layers'):
        inventory_digests(tmp_path, dict(outer, layers=[nested]), 'outer')
    path.write_bytes(raw[:-1] + b'x')
    with pytest.raises(ValueError, match='digest mismatch'):
        inventory_digests(tmp_path, outer, 'outer')


def test_metadata_preserves_rendering_settings_and_repeated_parameters():
    old = dict(parameters='stop A\nstop B\ntemperature 1', renderer='qwen4')
    check_runtime_metadata(old, dict(old, parameters='temperature  1\nstop A\nstop B'))
    with pytest.raises(ValueError, match='parameters'):
        check_runtime_metadata(old, dict(old, parameters='temperature 1\nstop B\nstop A'))
    with pytest.raises(ValueError, match='renderer'):
        check_runtime_metadata(old, dict(old, renderer='unknown'))


def test_qwen4_requires_audited_tokenizer_and_explicit_non_thinking_mode():
    model_info = {
        'general.architecture': 'qwen4exp',
        'tokenizer.ggml.pre': 'qwen4',
        'tokenizer.ggml.model': 'gpt2',
    }
    meta = dict(
        model_info=model_info,
        details=dict(family='qwen4exp', runner='llamacpp'),
        parser='qwen4',
        renderer='qwen4',
        capabilities=['completion'],
        thinking=dict(values=[False, 'high']),
    )
    settings = Settings('ollama', 16384, model=QWEN4)
    validate_metadata(meta, settings)
    for change in (dict(renderer='unknown'), dict(thinking={'values': ['high']}), dict(model_info={})):
        with pytest.raises(ValueError, match='renderer'):
            validate_metadata(dict(meta, **change), settings)
    with pytest.raises(ValueError, match='renderer'):
        validate_metadata(meta, Settings('ollama', 16384, model=QWEN4, thinking=True))


def test_port_preflight_rejects_an_existing_listener():
    import socket

    from benchmark_eval.backends import check_loopback_port

    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
        listener.listen(1)
        with pytest.raises(OSError):
            check_loopback_port(port)
    check_loopback_port(port)
