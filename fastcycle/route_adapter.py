"""Build separate inference views over shared MLX weights without mutating the model."""

from copy import copy
from dataclasses import dataclass
from types import SimpleNamespace

from benchmark_eval.storage import sha
from screening.prepare import need


@dataclass(frozen=True)
class Projection:
    layer: object
    left: object
    right: object

    def __call__(self, x):
        return self.layer(x) + (x @ self.left) @ self.right


def view(model, tensors, depth, rank):
    """Copy the relevant containers only. The original weights remain shared."""
    net = copy(model.backbone)
    need(0 < depth <= len(net.blocks) and rank > 0, 'Invalid residual dimensions')
    net.blocks = list(net.blocks)
    cfg = net.config
    expected = set()

    def layer(key, source, width, output):
        import mlx.core as mx

        names = key + '.left', key + '.right'
        need(all(name in tensors for name in names), 'Missing residual projection')
        expected.update(names)
        left, right = (tensors[name] for name in names)
        need(
            left.shape == (width, rank)
            and right.shape == (rank, output)
            and left.dtype == right.dtype == mx.float32,
            'Mismatched residual projection',
        )
        return Projection(source, left, right)

    for i in range(len(net.blocks) - depth, len(net.blocks)):
        block = copy(net.blocks[i])
        block.attn = copy(block.attn)
        prefix = f'blocks.{i}.'
        block.attn.qkv = layer(prefix + 'attn.qkv', block.attn.qkv, cfg.dim, 3 * cfg.dim)
        block.attn.out = layer(prefix + 'attn.out', block.attn.out, cfg.dim, cfg.dim)
        block.down = layer(prefix + 'down', block.down, cfg.hidden, cfg.dim)
        net.blocks[i] = block
    need(set(tensors) == expected, 'Unexpected adapter parameters')
    result = copy(model)
    result.backbone = net
    return result


def checked_view(model, path, digest, depth):
    import mlx.core as mx

    need(path.is_file() and not path.is_symlink() and sha(path) == digest, 'Adapter integrity check failed')
    tensors = mx.load(str(path))
    mx.eval(tensors)
    return view(model, tensors, depth, 16)


def compose(model, short, choice=None):
    """The three methods have no shared mutable switch or mode flag."""
    return SimpleNamespace(
        backbone=checked_view(model, *short, 6).backbone,
        rank=(checked_view(model, *choice, 4) if choice else model).rank,
        read=model.read,
    )
