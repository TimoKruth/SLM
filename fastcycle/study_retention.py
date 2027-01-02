"""Keep the original joint parent as a fixed teacher on training items."""

import shutil
from collections import Counter

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import (
    horizon_data,
    horizons,
    quota_panel,
    retired_precision,
    study_blank,
    study_passage,
    study_precision,
)
from . import study_tandem as prior
from . import tandem_data as data
from .run import verify
from .study_joint import parent

RUN = ROOT / 'runs/retention-2027-01-02'
REPORT = ROOT / 'reports' / RUN.name
PARENT = study_passage.RUN / '351m'
FOLDER = PARENT / 'checkpoint-0006778'
RECEIPT = study_passage.REPORT / 'aggregate.json'
PHASE = prior.PHASE
RECIPE = dict(
    prior.RECIPE,
    seconds=7200,
    active_seconds=1850,
    horizons=[600, 1200],
    panel_seed=27010311,
    quotas=dict(aqua_rat=96, logiqa=24, medqa=24, race=80),
    teacher_correct=0.75,
    teacher_wrong=0.25,
    inventory_plan='f5ce6aba6a000e09c6168723b0434479fca330129b708e38b8b93d829bd460d5',
    restore='351m/checkpoint-0006778',
    parent_step=6778,
    parent_tokens=11284788,
    parent_plan='5cba7b87644f124032b3804711fa0202a0903f8b884150526422a2eb6e059eee',
)
FILES = prior.FILES


def worker(phase):
    need(phase == PHASE, 'Invalid phase')
    return 'fastcycle.retention_worker'


def inputs(run):
    need(run == RUN and run.resolve() == run, 'Invalid directory')
    return [
        *study_precision.inputs(study_precision.RUN),
        study_precision.RUN / 'plan.json',
        study_precision.REPORT / 'preparation.json',
        *(
            ROOT / 'fastcycle' / (p + '.py')
            for p in (
                'study_precision',
                'retired_precision',
                'quota_panel',
                'retention_worker',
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
    return quota_panel.draw(run, tok, retired_precision, RECIPE['panel_seed'], RECIPE['quotas'])


def score(run, digest):
    prompts = read(run / 'requests.json')
    decisions = horizons.verify(run, digest, RECIPE['horizons'], prompts)
    results = study_blank.score(run, digest)
    labels = read(run / 'labels.json')
    for name, row in results.items():
        row['curve'] = {
            str(t): sum(y == p for (_, y), p in zip(labels, decisions[name, t], strict=True))
            for t in RECIPE['horizons']
        }
    return results


def prepare(run):
    need(run == RUN, 'Wrong run')
    plan = verify(study_precision, study_precision.RUN, RECIPE['inventory_plan'])
    need(plan['recipe']['parent_plan'] == RECIPE['parent_plan'], 'Parent plan drift')
    validate_parent()
    for p in ('keep.npz', 'training.json'):
        shutil.copyfile(study_precision.RUN / p, run / p)
        need(sha(run / p) == plan['inputs'][str(study_precision.RUN / p)], 'Training data changed')
    tok = load_tokenizer(parent())
    panel, table = draw(run, tok)
    coverage = {k: plan['coverage'][k] for k in ('dev', 'train', 'choice_train')}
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
