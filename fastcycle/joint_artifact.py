"""Verify or privately export a portable local experiment without loading MLX."""

import argparse
import json
import os
import shutil
from pathlib import Path

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from screening.prepare import need
from slm.artifacts import ModelFiles, load_tokenizer
from tools.screen_report import read

from .compact import MODES
from .study_joint import parent
from .study_joint_eval import TRAIN, WEIGHTS

REPORT = ROOT / 'reports/overnight-2026-12-30/compact.json'
DIGEST = '314a5e1b8466cd6fc412d07b5edbc2d09293d7e11cd467beba768b3c282eaa67'
TOKENIZER = '4b10034511a62aa45c28975562c526e56f1188349a9de1d09b8847c9e1fbaa4e'
COMPACT = ROOT / 'runs/compact-2026-12-30'
CONFIG = dict(vocab_size=16384, dim=768, layers=12, heads=12, hidden=2048, context=1024)


ADAPTERS = {
    'short': ('fallback', '0106e3312fc19a3b36d38a5d31f56e330bd6ac4e4ce806aa4f2d9caed5df05b1'),
}
PROFILES = {'none': (), 'short': ('short',)}


def sources(profile):
    need(isinstance(profile, str) and profile in PROFILES, 'Unknown adapter profile')
    return [ROOT / f'runs/{ADAPTERS[key][0]}-2026-12-30' for key in PROFILES[profile]]


def adapter_files(profile, directory=None):
    files = []
    roots = sources(profile)
    for key, source in zip(PROFILES[profile], roots, strict=True):
        if directory is None:
            need(
                read(source / 'status.json').get('status') == 'completed' and not (source / 'STOP').exists(),
                'No completed adapter',
            )
            path = source / 'adapter/adapter.safetensors'
        else:
            path = directory / (key + '.safetensors')
        digest = ADAPTERS[key][1]
        need(
            path.is_file() and not path.is_symlink() and sha(path) == digest, 'Adapter integrity check failed'
        )
        files.append((path, digest))
    return files


def package(mode, profile):
    sources(profile)
    meta = manifest(mode)
    if profile != 'none':
        need(mode in ('int8', 'fp32'), 'Adapters require int8 or fp32')
        meta = dict(
            meta, schema=2, profile=profile, adapters={key: ADAPTERS[key][1] for key in PROFILES[profile]}
        )
    return meta


def manifest(mode):
    need(mode in MODES and sha(REPORT) == DIGEST, 'Unsupported precision or altered evidence')
    meta = read(REPORT)['journals'][mode]
    return dict(
        schema=1,
        precision=mode,
        config=CONFIG,
        depth=4,
        weights=meta['weights'],
        size=meta['bytes'],
        tokenizer=TOKENIZER,
    )


def checked(files, expected):
    for path in (files.weights, files.tokenizer):
        need(path.is_file() and not path.is_symlink(), 'Expected regular local model files')
    need(
        files.config == expected['config']
        and files.weights.stat().st_size == expected['size']
        and sha(files.weights) == expected['weights']
        and sha(files.tokenizer) == expected['tokenizer'],
        'Model integrity check failed',
    )
    load_tokenizer(files)
    return files


def local(mode):
    source = TRAIN if mode == 'fp32' else COMPACT
    need(
        read(source / 'status.json').get('status') == 'completed' and not (source / 'STOP').exists(),
        'Experiment has no completed endpoint',
    )
    weights = WEIGHTS if mode == 'fp32' else COMPACT / mode / 'compact.safetensors'
    files = parent()
    return checked(ModelFiles(source, weights, files.config, files.tokenizer), manifest(mode))


def bundled(directory, mode=None, profile=None):
    need(not (directory / 'STOP').exists(), 'Bundle stopped')
    info = directory / 'manifest.json'
    need(info.is_file() and not info.is_symlink() and info.stat().st_size < 4096, 'Invalid bundle manifest')
    meta = read(info)
    need(isinstance(meta, dict), 'Unknown bundle')
    selected = meta.get('profile', 'none')
    need(meta == package(meta.get('precision'), selected), 'Unknown bundle')
    need(profile is None or profile == selected, 'Bundle adapter mismatch')
    need(mode is None or mode == meta['precision'], 'Bundle precision mismatch')
    files = ModelFiles(directory, directory / 'model.safetensors', CONFIG, directory / 'tokenizer.json')
    return checked(files, meta), meta['precision'], adapter_files(selected, directory)


def export(mode, destination, profile='none'):
    need(
        destination.parent.resolve() == (ROOT / 'runs').resolve() and destination.name not in ('.', '..'),
        'Export into a new private directory directly under runs',
    )
    meta = package(mode, profile)
    files = local(mode)
    extras = adapter_files(profile)
    destination.mkdir(mode=0o700, exist_ok=False)
    entries = [(files.weights, 'model.safetensors'), (files.tokenizer, 'tokenizer.json')]
    entries.extend(
        (path, key + '.safetensors') for key, (path, _) in zip(PROFILES[profile], extras, strict=True)
    )
    for src, name in entries:
        with src.open('rb') as source, (destination / name).open('xb') as out:
            shutil.copyfileobj(source, out)
            out.flush()
            os.fsync(out.fileno())
    adapter_files(profile, destination)
    checked(
        ModelFiles(destination, destination / 'model.safetensors', CONFIG, destination / 'tokenizer.json'),
        meta,
    )
    write(destination / 'manifest.json', meta)
    bundled(destination, mode, profile)


def verify(directory, mode=None, profile=None):
    files, actual, extras = bundled(directory, mode, profile)
    paths = [files.weights, files.tokenizer, directory / 'manifest.json', *(p for p, _ in extras)]
    return dict(
        verified=True,
        precision=actual,
        adapters=[p.stem for p, _ in extras],
        bytes=sum(p.stat().st_size for p in paths),
        inference_started=False,
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--precision', choices=MODES)
    parser.add_argument('--adapters', choices=PROFILES)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--output', type=Path, help='Create a new private bundle under runs')
    action.add_argument('--verify', type=Path, help='Check a bundle without loading the model')
    args = parser.parse_args()
    try:
        if args.verify:
            print(json.dumps(verify(args.verify, args.precision, args.adapters)))
            return
        need(args.precision, 'Export requires --precision')
        export(args.precision, args.output, args.adapters or 'none')
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(args.output.resolve())


if __name__ == '__main__':
    main()
