"""Train one shared-passage track and one continued decoder with sealed intermediate scores."""

from benchmark_eval.storage import write
from screening.prepare import need
from tools.screen_report import read

from . import horizons, passage_data
from . import study_passage as study
from . import tandem_worker as base
from .blank_worker import control as empty
from .joint_worker import make_step
from .paired_stage import launch
from .rival_worker import Track as Previous
from .rival_worker import restore
from .switch_worker import Stream as Matched
from .switch_worker import objective


class Stream(Matched):
    def __init__(self, run, buckets, tok):
        base.Stream.__init__(self, run, buckets)
        rows = read(run / 'passages.json')
        need(len(rows) == read(run / 'coverage.json')['passages'] >= 500, 'Changed passage count')
        self.groups = passage_data.pool(rows, tok)


def control(track, key, run, tok, prompts, guard):
    if key.endswith('-start'):
        track.probe = lambda t: horizons.record(track, t, tok, prompts, guard)
    return empty(track, key, run, tok, prompts, guard)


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
