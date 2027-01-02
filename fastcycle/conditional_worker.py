"""Ask what the math question adds to each answer's score."""

from benchmark_eval.storage import write
from screening.prepare import need

from . import study_conditional as study
from . import tandem_worker as base
from .blank_worker import Stream as Paired
from .blank_worker import control
from .joint_worker import make_step
from .paired_stage import launch
from .rival_worker import Track as Previous
from .rival_worker import restore


def conditional_loss(logits, labels):
    import mlx.core as mx
    import mlx.nn as nn

    pairs = logits.reshape(-1, 2, logits.shape[-1])
    full, blank = (v.squeeze(1) for v in mx.split(pairs, 2, axis=1))
    gold = labels.reshape(-1, 2, labels.shape[1])[:, 0, :]
    valid = gold[:, 1:] >= 0

    def loss(scores):
        return nn.losses.cross_entropy(mx.where(valid, scores, -1e9), gold[:, 0], reduction='mean')

    weight = study.RECIPE['contrast_weight']
    return (1 - weight) * loss(full) + weight * loss(full - mx.stop_gradient(blank))


def objective(model, x, labels):
    return conditional_loss(model.rank(x, labels[:, 1:]), labels)


def stream(name, run, buckets, tok):
    if name == '351m':
        return base.Stream(run, buckets)
    need(name == '98m', 'Unknown track')
    math = {k: v for k, v in buckets.items() if k[0] == 'aqua_rat'}
    need(sum(map(len, math.values())) == 6000, 'Wrong math pool')
    return Paired(run, math, tok)


class Track(base.Track):
    local = Previous.local

    def __init__(self, run, name, buckets, auth, tok):
        super().__init__(run, name, buckets, auth)
        if name == '351m':
            restore(self, study.PARENT, study.validate_parent(), auth['plan_sha256'])
        else:
            need(name == '98m', 'Unexpected track')
            self.stream = stream(name, run, buckets, tok)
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


if __name__ == '__main__':
    launch(study, Track, control, globals()['_slm_perf'])
