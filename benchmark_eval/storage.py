"""Atomic private files and immutable one-shot evaluation directories."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

RUN_MARKERS = (
    'status.json',
    'responses.jsonl',
    'STOP',
    'AUTHORIZATION.json',
    'summary.json',
    'REPORT.md',
    'RUN_CONDITIONS.json',
    'residency.json',
    'worker.log',
    'ollama.log',
)


def markers(run):
    return [name for name in RUN_MARKERS if os.path.lexists(run / name)]


def sha(path, check=None):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            if check is not None:
                check()
            h.update(block)
    return h.hexdigest()


def read_plan(run, expected_hash=None):
    # Parse the same bytes whose digest was authorized, even across a replacement.
    content = (run / 'plan.json').read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if expected_hash is not None and digest != expected_hash:
        raise ValueError('Plan hash mismatch')
    plan = json.loads(content)
    if not isinstance(plan, dict):
        raise ValueError('Expected a plan object')
    return plan, digest


def write_text(path, text):
    path = Path(path)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name + '-')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temp).unlink(missing_ok=True)


def write(path, value):
    write_text(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
