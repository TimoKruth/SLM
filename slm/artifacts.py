"""Read-only validation of local inference artifacts, without importing MLX."""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

SPECIAL_TOKENS = ('<bos>', '<eos>', '<pad>', '<question>', '<answer>')


@dataclass(frozen=True)
class ModelFiles:
    directory: Path
    weights: Path
    config: dict
    tokenizer: Path

    @property
    def inputs(self):
        return (
            self.directory / 'config.json',
            self.tokenizer,
            self.weights.parent / 'model_config.json',
            self.weights,
        )


def _file(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Missing model file or unsupported symbolic link: {path}')
    return path


def _object(path):
    obj = json.loads(_file(path).read_bytes())
    if not isinstance(obj, dict):
        raise ValueError(f'Expected a JSON object in {path.name}')
    return obj


def resolve_model(directory, checkpoint='latest'):
    """Only complete numbered checkpoints beneath the selected model are eligible."""
    directory = Path(directory).expanduser().resolve()
    if not (directory / 'config.json').is_file() and (directory / 'model/config.json').is_file():
        directory = (directory / 'model').resolve()
    config = _object(directory / 'config.json').get('model')
    if checkpoint == 'latest':
        checkpoint = _object(directory / 'latest.json').get('checkpoint')
    if not isinstance(checkpoint, str) or not re.fullmatch(r'checkpoint-[0-9]+', checkpoint):
        raise ValueError('Missing model file or invalid numbered checkpoint directory')
    folder = directory / checkpoint
    if folder.is_symlink():
        raise ValueError('Checkpoint directory cannot be a symbolic link')
    weights = _file(folder / 'model.safetensors')
    tokenizer = _file(directory / 'tokenizer.json')
    if _object(folder / 'model_config.json') != config:
        raise ValueError('Checkpoint architecture does not match model/config.json')
    if (
        set(config) != {'dim', 'layers', 'heads', 'hidden', 'context', 'vocab_size'}
        or any(type(v) is not int or v <= 0 for v in config.values())
        or config['dim'] % (2 * config['heads'])
    ):
        raise ValueError('Invalid decoder architecture or rotary head dimensions')
    return ModelFiles(directory, weights, config, tokenizer)


def validate_weights(files):
    """Check all tensor names, shapes, extents and file length before allocating a model."""
    with files.weights.open('rb') as stream:
        size = int.from_bytes(stream.read(8), 'little')
        if not 1 <= size <= 16 * 1024**2:
            raise ValueError('Invalid safetensors header size')
        tensors = json.loads(stream.read(size))
    c = files.config
    if not isinstance(tensors, dict):
        raise ValueError('Invalid safetensors header')
    tensors.pop('__metadata__', None)
    if len(tensors) != 2 + 7 * c['layers']:
        raise ValueError('Incorrect number of checkpoint tensors')
    d, h = c['dim'], c['hidden']
    expected = {'embedding.weight': [c['vocab_size'], d], 'norm.weight': [d]}
    for i in range(c['layers']):
        for name, shape in {
            'norm1': [d],
            'norm2': [d],
            'attn.qkv': [3 * d, d],
            'attn.out': [d, d],
            'up': [h, d],
            'gate': [h, d],
            'down': [d, h],
        }.items():
            expected[f'blocks.{i}.{name}.weight'] = shape
    ranges = []
    for key, shape in expected.items():
        item = tensors.get(key)
        if not isinstance(item, dict) or item.get('shape') != shape:
            raise ValueError(f'Checkpoint tensor missing or wrong shape: {key}')
        offsets = item.get('data_offsets')
        width = {'F32': 4, 'F16': 2, 'BF16': 2}.get(str(item.get('dtype')))
        if (
            not width
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(x) is not int for x in offsets)
            or offsets[1] - offsets[0] != width * math.prod(shape)
        ):
            raise ValueError(f'Invalid tensor type or byte range: {key}')
        ranges.append(offsets)
    cursor = 0
    for start, end in sorted(ranges):
        if start != cursor:
            raise ValueError('Checkpoint byte ranges overlap or contain gaps')
        cursor = end
    if files.weights.stat().st_size != 8 + size + cursor:
        raise ValueError('Checkpoint payload length mismatch')
    return sum(math.prod(shape) for shape in expected.values())


def load_tokenizer(files):
    from tokenizers import Tokenizer

    try:
        tokenizer = Tokenizer.from_file(str(files.tokenizer))
    except Exception as exc:
        raise ValueError('Cannot parse tokenizer.json') from exc
    if tokenizer.get_vocab_size() != files.config['vocab_size']:
        raise ValueError('Tokenizer vocabulary size does not match the model')
    if tokenizer.truncation is not None or tokenizer.padding is not None:
        raise ValueError('Tokenizer must not automatically truncate or pad prompts')
    for token in SPECIAL_TOKENS:
        token_id = tokenizer.token_to_id(token)
        if token_id is None or tokenizer.encode(token).ids != [token_id]:
            raise ValueError(f'Tokenizer is missing a required control token: {token}')
    return tokenizer
