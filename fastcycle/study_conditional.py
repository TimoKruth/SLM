"""Focus small-model choice training on the contribution of the math question."""

import shutil
from collections import Counter

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from screening.prepare import need
from slm.artifacts import load_tokenizer

from . import (
    horizon_data,
    quota_panel,
    retired_retention,
    study_blank,
    study_passage,
    study_retention,
)
from . import study_tandem as prior
from . import tandem_data as data
from .run import verify
from .study_joint import parent

RUN = ROOT / 'runs/conditional-2027-01-02'
REPORT = ROOT / 'reports' / RUN.name
PARENT = study_passage.RUN / '351m'
FOLDER = PARENT / 'checkpoint-0006778'
RECEIPT = study_passage.REPORT / 'aggregate.json'
PHASE = prior.PHASE
RECIPE = dict(
    prior.RECIPE,
    seconds=2700,
    active_seconds=600,
    panel_seed=27010331,
    quotas=dict(aqua_rat=320),
    contrast_weight=0.5,
    inventory_plan='574fa4a59e0be4df6cb2f843241eb601db5e91bcea01b97cc277ca3654b970b6',
    restore='351m/checkpoint-0006778',
    parent_step=6778,
    parent_tokens=11284788,
    parent_plan='5cba7b87644f124032b3804711fa0202a0903f8b884150526422a2eb6e059eee',
)
FILES = prior.FILES


def worker(phase):
    need(phase == PHASE, 'Invalid phase')
    return 'fastcycle.conditional_worker'


def inputs(run):
    need(run == RUN and run.resolve() == run, 'Invalid directory')
    return [
        *study_retention.inputs(study_retention.RUN),
        study_retention.RUN / 'plan.json',
        study_retention.REPORT / 'preparation.json',
        *(
            ROOT / 'fastcycle' / (p + '.py')
            for p in (
                'study_retention',
                'retired_retention',
                'conditional_worker',
            )
        ),
        REPORT / 'PROTOCOL.md',
        RECEIPT,
        PARENT / 'latest.json',
        *(FOLDER / p for p in ('model.safetensors', 'optimizer.npz', 'state.json', 'model_config.json')),
        *(run / p for p in FILES),
    ]


def validate_parent():
    return horizon_data.validate_parent(PARENT, FOLDER, RECEIPT, RECIPE)


def draw(run, tok):
    return quota_panel.draw(run, tok, retired_retention, RECIPE['panel_seed'], RECIPE['quotas'])


score = study_blank.score


def prepare(run):
    need(run == RUN, 'Wrong run')
    plan = verify(study_retention, study_retention.RUN, RECIPE['inventory_plan'])
    need(plan['recipe']['parent_plan'] == RECIPE['parent_plan'], 'Parent plan drift')
    validate_parent()
    for p in ('keep.npz', 'training.json'):
        shutil.copyfile(study_retention.RUN / p, run / p)
        need(sha(run / p) == plan['inputs'][str(study_retention.RUN / p)], 'Training data changed')
    tok = load_tokenizer(parent())
    panel, table = draw(run, tok)
    coverage = {k: plan['coverage'][k] for k in ('dev', 'train', 'choice_train')}
    need(coverage['choice_train']['aqua_rat'] == 6000, 'Unexpected training population')
    coverage.update(
        items=len(panel),
        choice_dev=Counter(s for s, _, _, _ in panel),
        capacity=table,
        option_counts=Counter(str(len(data.parse_options(p).texts)) for _, _, p, _ in panel),
    )
    write(run / 'retire.json', [[g, p] for _, g, p, _ in panel])
    write(run / 'requests.json', [p for _, _, p, _ in panel])
    write(run / 'labels.json', [[s, y] for s, _, _, y in panel])
    write(run / 'coverage.json', coverage)
    return coverage
