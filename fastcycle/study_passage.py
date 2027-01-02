"""Train on same-passage distractors and lock earlier horizons before any grading."""

import shutil
from collections import Counter

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from screening.prepare import need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import horizon_data, horizons, passage_data, retired_switch, study_blank, study_switch
from . import study_tandem as prior
from . import tandem_data as data
from .run import verify
from .study_joint import parent

RUN = ROOT / 'runs/passage-2027-01-02'
REPORT = ROOT / 'reports' / RUN.name
PARENT = study_switch.RUN / '351m'
FOLDER = PARENT / 'checkpoint-0004572'
RECEIPT = study_switch.REPORT / 'aggregate.json'
PHASE = prior.PHASE
RECIPE = dict(
    prior.RECIPE,
    seconds=7200,
    active_seconds=1850,
    horizons=[600, 1200],
    panel_seed=27010281,
    quartet_seed=27010280,
    restore='351m/checkpoint-0004572',
    parent_step=4572,
    parent_tokens=7609230,
    parent_plan='0b5e11f0671638ef2e52322635c3e063385b4bc7078ab4d1e98658396a34234f',
)
FILES = [*prior.FILES, 'passages.json']


def worker(phase):
    need(phase == PHASE, 'Invalid phase')
    return 'fastcycle.passage_worker'


def inputs(run):
    need(run == RUN and run.resolve() == run, 'Invalid directory')
    return [
        *study_switch.inputs(study_switch.RUN),
        study_switch.RUN / 'plan.json',
        study_switch.REPORT / 'preparation.json',
        *(
            ROOT / 'fastcycle' / (p + '.py')
            for p in (
                'study_switch',
                'retired_switch',
                'horizons',
                'horizon_data',
                'passage_data',
                'passage_worker',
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
    return horizon_data.draw(run, tok, retired_switch, RECIPE['panel_seed'])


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
    plan = verify(study_switch, study_switch.RUN, RECIPE['parent_plan'])
    validate_parent()
    for p in ('keep.npz', 'training.json'):
        shutil.copyfile(study_switch.RUN / p, run / p)
        need(sha(run / p) == plan['inputs'][str(study_switch.RUN / p)], 'Training data changed')
    tok = load_tokenizer(parent())
    groups = passage_data.draw(run, tok, RECIPE['quartet_seed'])
    write(run / 'passages.json', groups)
    panel, table = draw(run, tok)
    coverage = {k: plan['coverage'][k] for k in ('dev', 'train', 'choice_train')}
    coverage.update(
        items=len(panel),
        passages=len(groups),
        choice_dev=Counter(s for s, _, _, _ in panel),
        capacity=table,
        option_counts=Counter(str(len(data.parse_options(p).texts)) for _, _, p, _ in panel),
    )
    write(run / 'retire.json', [[g, p] for _, g, p, _ in panel])
    write(run / 'requests.json', [p for _, _, p, _ in panel])
    write(run / 'labels.json', [[s, y] for s, _, _, y in panel])
    write(run / 'coverage.json', coverage)
    return coverage
