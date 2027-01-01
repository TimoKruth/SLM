"""One continuation to the first whole update crossing 100 million tokens."""

from collections import Counter

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from screening.prepare import need
from slm.artifacts import resolve_model, validate_weights
from tools.screen_report import read

from . import study_scratch as prior
from .scratch_data import sampler

RUN = ROOT / 'runs/hundred-2027-01-01'
REPORT = ROOT / 'reports/hundred-2027-01-01'
PARENT = prior.RUN / 'model'
RECEIPT = prior.PROTOCOL.with_name('training.json')
START_STEP = 28834
START_TOKENS = 52716294
TARGET = 100000000
PHASE = 'hundred'
RECIPE = dict(
    **{k: v for k, v in prior.RECIPE.items() if k not in ('deadline', 'phases', 'initialization')},
    seconds=57600,
    phases=[PHASE],
    initialization='resume',
    parent_step=START_STEP,
    parent_tokens=START_TOKENS,
    target=TARGET,
)


def worker(phase):
    need(phase == PHASE, 'Invalid continuation')
    return 'fastcycle.hundred_worker'


def inputs(run):
    need(run == RUN and run.resolve() == run, 'Wrong continuation directory')
    f = resolve_model(PARENT)
    return [
        *prior.inputs(prior.RUN),
        prior.PROTOCOL,
        RECEIPT,
        REPORT / 'PROTOCOL.md',
        prior.RUN / 'plan.json',
        prior.RUN / 'authorization.json',
        PARENT / 'latest.json',
        *f.inputs,
        f.weights.parent / 'optimizer.npz',
        f.weights.parent / 'state.json',
        ROOT / 'fastcycle/study_scratch.py',
        ROOT / 'fastcycle/hundred_worker.py',
    ]


def next_endpoint(data, state, target):
    need(0 < state['tokens'] < target and state['step'] > 0, 'Target already reached')
    step, tokens = state['step'], state['tokens']
    totals = Counter(state['source_tokens'])
    data.rng.bit_generator.state = state['sampler_state']
    while tokens < target:
        _, _, mask, _ = data.batch(RECIPE['batch_size'])
        count = int(mask.sum())
        need(
            0 < count <= 2048 and count == sum(data.last_batch_source_tokens.values()), 'Invalid packed batch'
        )
        step += 1
        tokens += count
        totals.update(data.last_batch_source_tokens)
    return dict(
        step=step, tokens=tokens, source_tokens=dict(totals), sampler_state=data.rng.bit_generator.state
    )


def prepare(run):
    from .run import verify

    need(run == RUN, 'Wrong run')
    receipt = read(RECEIPT)
    verify(prior, prior.RUN, receipt['plan_sha256'])
    ck = receipt['checkpoint']
    f = resolve_model(PARENT)
    need(validate_weights(f) == RECIPE['parameters'] and f.config == RECIPE['model'], 'Wrong decoder')
    folder = f.weights.parent
    need(folder.name == ck['name'] == 'checkpoint-0028834', 'Wrong parent')
    for key, p in [('state', 'state.json'), ('optimizer', 'optimizer.npz'), ('weights', 'model.safetensors')]:
        need(sha(folder / p) == ck[key + '_sha256'], 'Changed parent ' + key)
    state = read(folder / 'state.json')
    need(
        state['signature'] == receipt['plan_sha256']
        and state['step'] == START_STEP
        and state['tokens'] == START_TOKENS,
        'Wrong training clock',
    )
    return next_endpoint(sampler(prior.RUN, 'train', RECIPE['seed']), state, TARGET)
