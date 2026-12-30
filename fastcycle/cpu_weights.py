"""Optional dense CPU inference from a verified compact checkpoint."""

from screening.prepare import need


def expand(model, guard):
    """Expand affine weights once. Keep the original tied embedding and the same quantization error."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_map

    need(mx.default_device() == mx.cpu, 'Expansion is CPU only')
    count = 0

    def dense(layer):
        nonlocal count
        if not isinstance(layer, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            return layer
        guard()
        need(
            layer.mode == 'affine' and layer.bits in (4, 8) and layer.group_size == 64,
            'Unexpected quantization settings',
        )
        weights = mx.dequantize(
            layer.weight,
            layer.scales,
            layer.biases,
            group_size=layer.group_size,
            bits=layer.bits,
            mode=layer.mode,
            dtype=mx.float32,
        )
        rows, cols = weights.shape
        if isinstance(layer, nn.QuantizedEmbedding):
            replaced = nn.Embedding(rows, cols)
        else:
            need('bias' not in layer, 'Expected bias-free projection')
            replaced = nn.Linear(cols, rows, bias=False)
        replaced.weight = weights
        mx.eval(weights)
        count += 1
        return replaced

    net = model.backbone
    leaves = tree_map(dense, net.leaf_modules(), is_leaf=nn.Module.is_module)
    need(count == 1 + 5 * len(net.blocks), 'Expected a fully quantized backbone')
    guard()
    net.update_modules(leaves)
    model.eval()
    return model
