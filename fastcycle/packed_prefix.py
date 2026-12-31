"""Pack equal histories within groups of pure row-wise heads on a frozen causal backbone."""

import mlx.core as mx

from .shared_prefix import forward


def branch(net, heads, prompts, steps, guard, stops, *, group=4):
    """Match shared_prefix.branch for independent row-wise, deterministic heads.

    Head inputs preserve the original batch size and order. A finished slot can
    contain an arbitrary placeholder, so the head must not mix rows. Group size
    bounds the maximum number of active cache rows to group * len(prompts).
    """
    if not prompts or not all(prompts) or not heads or steps <= 0 or type(group) is not int or group <= 0:
        raise ValueError('Incomplete batch or invalid group')
    width = max(map(len, prompts))
    if width + steps > net.config.context:
        raise ValueError('Context exceeded')
    guard()
    pad = [width - len(p) for p in prompts]
    inputs = mx.array([[0] * n + p for n, p in zip(pad, prompts, strict=True)], dtype=mx.int32)
    padding = mx.array(pad)[:, None, None, None]
    z, prefix = forward(net, inputs, padding)
    mx.eval(z, prefix)
    answers = {name: [[] for _ in prompts] for name in heads}
    names = list(heads)
    for i in range(0, len(names), group):
        _continue(
            net,
            {name: heads[name] for name in names[i : i + group]},
            answers,
            z,
            prefix,
            padding,
            steps,
            guard,
            stops,
        )
    return answers


def _continue(net, heads, answers, z, cache, padding, steps, guard, stops):
    # At t=0 the immutable parent is the prompt row. At t+1 a row is
    # identified by the complete previous parent and the newly chosen token.
    batch = z.shape[0]
    active = {name: list(range(batch)) for name in heads}
    for t in range(steps):
        guard()
        decisions = []
        for name, slots in active.items():
            state = z if not t else mx.take(z, mx.array([i if i is not None else 0 for i in slots]), axis=0)
            logits = net.embedding.as_linear(heads[name](state))
            decisions.append(mx.argmax(logits, axis=-1))
        tokens = mx.stack(decisions).tolist()
        unique = {}
        remaining = {}
        for (name, slots), ids in zip(active.items(), tokens, strict=True):
            next_rows = [None] * batch
            for r, (parent, token) in enumerate(zip(slots, ids, strict=True)):
                if parent is None or token in stops:
                    continue
                answers[name][r].append(token)
                next_rows[r] = unique.setdefault((parent, token), len(unique))
            if any(row is not None for row in next_rows):
                remaining[name] = next_rows
        if not remaining or t + 1 == steps:
            return
        active = remaining
        parents, values = zip(*unique, strict=True)
        index = mx.array(list(parents), dtype=mx.int32)
        padding = mx.take(padding, index, axis=0)
        cache = tuple((mx.take(k, index, axis=0), mx.take(v, index, axis=0)) for k, v in cache)
        z, cache = forward(net, mx.array(list(values), dtype=mx.int32)[:, None], padding, cache)
