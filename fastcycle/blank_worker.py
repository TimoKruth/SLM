"""Full-question supervision with a uniform target on a paired question-free view."""

from dataclasses import replace

import numpy as np

from benchmark_eval.storage import sha, write
from screening.prepare import need

from . import study_blank as study
from . import tandem_worker as base
from .joint_batch import chunks, pad
from .joint_worker import make_step
from .paired_stage import launch
from .rival_worker import Track as Previous
from .rival_worker import restore


def blank_loss(logits, targets, valid):
    import mlx.core as mx
    import mlx.nn as nn

    pairs = logits.reshape(-1, 2, logits.shape[-1])
    full, blank = mx.split(pairs, 2, axis=1)
    target = targets.reshape(-1, 2)[:, 0]
    ce = nn.losses.cross_entropy(full.squeeze(1), target, reduction='mean')
    mask = valid.reshape(-1, 2, logits.shape[-1])[:, 1, :]
    count = mx.sum(mask, axis=-1).astype(mx.float32)
    logp = nn.log_softmax(mx.where(mask, blank.squeeze(1), -1e9), axis=-1)
    kl = -mx.sum(mx.where(mask, logp, 0.0), axis=-1) / count - mx.log(count)
    return ce + study.RECIPE['uniform_penalty'] * mx.mean(kl)


def objective(model, x, labels):
    return blank_loss(model.rank(x, labels[:, 1:]), labels[:, 0], labels[:, 1:] >= 0)


def paired(buckets, rng, prefix):
    sources = sorted({s for s, _ in buckets})
    s = sources[int(rng.integers(len(sources)))]
    widths = [w for w in study.data.WIDTHS if (s, w) in buckets]
    sizes = np.array([len(buckets[s, w]) for w in widths])
    w = int(rng.choice(widths, p=sizes / sizes.sum()))
    rows = buckets[s, w]
    ids = np.zeros((2048 // w, w), dtype=np.int32)
    labels = []
    for i, index in enumerate(rng.integers(len(rows), size=len(ids) // 2)):
        item, y = rows[index]
        order = rng.permutation(len(item.options)).tolist()
        for j, view in enumerate((item, replace(item, prefix=prefix))):
            seq, ends = view.ordered(order)
            need(len(seq) <= w, 'Blank input out of bucket')
            ids[2 * i + j, : len(seq)] = seq
            labels.append([y if j == 0 else -1, *ends])
    return s, ids, np.asarray(labels, dtype=np.int32)


class Stream(base.Stream):
    def __init__(self, run, buckets, tok):
        super().__init__(run, buckets)
        self.prefix = tok.encode('<bos><question>\n\n<answer>\n').ids

    def batch(self, name, step):
        if name != '98m' or (step + 1) % study.prior.TRACKS[name]['period']:
            return super().batch(name, step)
        source, ids, labels = paired(self.buckets, self.order, self.prefix)
        return 'choice', (ids, labels), {source: int(np.count_nonzero(ids))}, len(ids) // 2


class Track(base.Track):
    local = Previous.local

    def __init__(self, run, name, buckets, auth, tok):
        super().__init__(run, name, buckets, auth)
        if name == '351m':
            restore(self, study.PARENT, study.validate_parent(), auth['plan_sha256'])
        else:
            need(name == '98m', 'Unexpected track')
            self.stream = Stream(run, buckets, tok)
            self.steps['choice'] = make_step(self.model, self.opt, objective)
        self.initial_step = self.state['step']
        self.initial_tokens = self.state['tokens']
        write(
            self.folder / 'config.json',
            dict(
                recipe=study.RECIPE,
                track=name,
                plan_sha256=auth['plan_sha256'],
                initial_step=self.initial_step,
                initial_tokens=self.initial_tokens,
                origin=study.RECIPE['restore'] if name == '351m' else study.prior.gap.BASE,
            ),
        )


def control(track, key, run, tok, prompts, guard):
    import mlx.core as mx

    items = []
    for i, p in enumerate(prompts):
        item = study.data.encode_options(tok, replace(study.data.parse_options(p), stem=''))
        n = len(item.options)
        for j, order in enumerate((range(n), list(reversed(range(n))))):
            seq, ends = item.ordered(order)
            items.append((i, seq, j, ends, n))
    scores = np.full((len(prompts), 2, 8), np.nan, dtype=np.float32)
    track.model.eval()
    try:
        for batch in chunks(items, 16, 4096):
            guard()
            x = mx.array(pad([item[1] for item in batch]))
            logits = track.model.rank(x, mx.array([item[3] for item in batch]))
            for (i, _, j, _, n), row in zip(batch, logits.tolist(), strict=True):
                scores[i, j, :n] = row[:n]
    finally:
        track.model.train()
    study.prior.predictions(scores, prompts)
    path = run / (key + '-empty.npy')
    with path.open('xb') as f:
        np.save(f, scores, allow_pickle=False)
    return sha(path)


if __name__ == '__main__':
    launch(study, Track, control, globals()['_slm_perf'])
