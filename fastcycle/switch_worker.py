"""Natural order consistency interleaved with bidirectional question-answer matching."""

import numpy as np

from benchmark_eval.storage import write
from screening.prepare import need
from tools.screen_report import read

from . import quartets
from . import study_switch as study
from . import tandem_worker as base
from .blank_worker import control
from .joint_worker import make_step
from .paired_stage import launch
from .rival_worker import Track as Previous
from .rival_worker import consistent, restore


def matching(logits, targets):
    import mlx.nn as nn

    transpose = logits.reshape(-1, 4, 4).transpose(0, 2, 1).reshape(-1, 4)
    return 0.5 * (
        nn.losses.cross_entropy(logits, targets, reduction='mean')
        + nn.losses.cross_entropy(transpose, targets, reduction='mean')
    )


def objective(model, x, labels):
    # Four ends for quartets, eight (including padding) for natural items.
    if labels.shape[1] == 5:
        return matching(model.rank(x, labels[:, 1:]), labels[:, 0])
    return consistent(model, x, labels)


class Stream(base.Stream):
    def __init__(self, run, buckets, tok):
        super().__init__(run, buckets)
        self.groups = quartets.build(read(run / 'training.json'), tok, study.RECIPE['quartet_seed'])
        need(
            quartets.inventory(self.groups) == read(run / 'coverage.json')['quartets'], 'Matching pool drift'
        )

    def batch(self, name, step):
        if name != '98m' or (step + 1) % 4:
            return super().batch(name, step)
        source, ids, labels = quartets.batch(self.groups, self.order)
        return 'choice', (ids, labels), {source: int(np.count_nonzero(ids))}, len(ids)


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


if __name__ == '__main__':
    launch(study, Track, control, globals()['_slm_perf'])
