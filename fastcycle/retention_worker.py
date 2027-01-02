"""Use the unmodified joint ranker to regularize both natural question orderings."""

from benchmark_eval.storage import sha, write
from screening.prepare import need

from . import study_retention as study
from . import tandem_worker as base
from .joint_worker import make_step
from .paired_stage import launch
from .passage_worker import control as evaluate_control
from .rival_worker import Track as Previous
from .rival_worker import pair_mean, restore


def retention_loss(logits, reference, targets):
    import mlx.core as mx
    import mlx.nn as nn

    pooled = mx.stop_gradient(pair_mean(reference))
    correct = mx.argmax(pooled, axis=1) == targets.reshape(-1, 2)[:, 0]
    weight = mx.where(correct, study.RECIPE['teacher_correct'], study.RECIPE['teacher_wrong'])
    soft = mx.repeat(mx.softmax(pooled, axis=1), 2, axis=0)
    weight = mx.repeat(weight, 2, axis=0)
    logp = nn.log_softmax(logits, axis=1)
    hard = mx.take_along_axis(logp, targets[:, None], axis=1).squeeze(1)
    return -mx.mean((1 - weight) * hard + weight * mx.sum(soft * logp, axis=1))


def objective(teacher):
    def forward(model, x, labels):
        ends = labels[:, 1:]
        return retention_loss(model.rank(x, ends), teacher.rank(x, ends), labels[:, 0])

    return forward


def verify_teacher(teacher, path):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    current = dict(tree_flatten(teacher.parameters()))
    original = mx.load(str(path))
    need(current.keys() == original.keys(), 'Teacher keys changed')
    need(
        mx.all(mx.stack([mx.array_equal(current[k], v) for k, v in original.items()])).item(),
        'Teacher weights changed',
    )


def control(track, key, run, tok, prompts, guard):
    if key == '98m-end':
        guard()
        path = study.prior.gap.WEIGHTS
        verify_teacher(track.teacher, path)
        need(sha(path) == study.prior.gap.BASE, 'Parent file changed')
        write(
            run / 'teacher.json',
            dict(
                plan=track.state['signature'],
                weights=study.prior.gap.BASE,
                updates=track.state['updates']['choice'],
            ),
        )
    return evaluate_control(track, key, run, tok, prompts, guard)


class Track(base.Track):
    local = Previous.local

    def update(self, monitor):
        before = self.state['seconds']
        row = super().update(monitor)
        for t in study.RECIPE['horizons']:
            if before < t <= row['seconds']:
                self.probe(t)
        return row

    def __init__(self, run, name, buckets, auth, tok):
        super().__init__(run, name, buckets, auth)
        if name == '351m':
            restore(self, study.PARENT, study.validate_parent(), auth['plan_sha256'])
        else:
            from .joint_model import JointModel

            need(name == '98m', 'Unexpected model')
            self.teacher = JointModel(self.model.config, 4)
            self.teacher.load_weights(str(study.prior.gap.WEIGHTS), strict=True)
            self.teacher.eval()
            self.teacher.freeze()
            verify_teacher(self.teacher, study.prior.gap.WEIGHTS)
            self.steps['choice'] = make_step(self.model, self.opt, objective(self.teacher))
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
