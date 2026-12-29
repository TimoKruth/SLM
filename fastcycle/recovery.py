"""Publish an atomic rolling training snapshot, never an evaluation candidate."""

import os
import shutil

from benchmark_eval.storage import sha, write


def snapshot(folder, model, opt, row, plan_sha256):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    pending = folder / 'pending'
    pending.mkdir(mode=0o700)
    weights = pending / 'weights.safetensors'
    state = pending / 'optimizer.safetensors'
    model.save_weights(str(weights))
    mx.save_safetensors(str(state), dict(tree_flatten(opt.state)))
    for path in (weights, state):
        with path.open('rb') as f:
            os.fsync(f.fileno())
    write(
        pending / 'state.json',
        dict(last=row, plan_sha256=plan_sha256, weights=sha(weights), optimizer=sha(state)),
    )
    name = f'recovery-{row["step"]:07d}'
    pending.rename(folder / name)
    write(folder / 'recovery.json', dict(folder=name, step=row['step']))
    for old in folder.glob('recovery-???????'):
        if old.name != name and old.name[9:].isdigit() and not old.is_symlink():
            shutil.rmtree(old)
