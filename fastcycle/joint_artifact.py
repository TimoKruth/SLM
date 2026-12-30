"""Verify or privately export a portable local experiment without loading MLX."""

import argparse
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


def bundled(directory, mode=None):
    info = directory / 'manifest.json'
    need(info.is_file() and not info.is_symlink() and info.stat().st_size < 4096, 'Invalid bundle manifest')
    meta = read(info)
    need(isinstance(meta, dict) and meta == manifest(meta.get('precision')), 'Unknown bundle')
    need(mode is None or mode == meta['precision'], 'Bundle precision mismatch')
    files = ModelFiles(directory, directory / 'model.safetensors', CONFIG, directory / 'tokenizer.json')
    return checked(files, meta), meta['precision']


def export(mode, destination):
    need(
        destination.parent.resolve() == (ROOT / 'runs').resolve() and destination.name not in ('.', '..'),
        'Export into a new private directory directly under runs',
    )
    files = local(mode)
    destination.mkdir(mode=0o700, exist_ok=False)
    for src, name in [(files.weights, 'model.safetensors'), (files.tokenizer, 'tokenizer.json')]:
        with src.open('rb') as source, (destination / name).open('xb') as out:
            shutil.copyfileobj(source, out)
            out.flush()
            os.fsync(out.fileno())
    meta = manifest(mode)
    checked(
        ModelFiles(destination, destination / 'model.safetensors', CONFIG, destination / 'tokenizer.json'),
        meta,
    )
    write(destination / 'manifest.json', meta)
    bundled(destination, mode)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--precision', choices=MODES, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        export(args.precision, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(args.output.resolve())


if __name__ == '__main__':
    main()
