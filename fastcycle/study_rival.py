"""A fresh choice panel with protected diagnostic batches and a pinned large parent."""

import random
import shutil
from collections import Counter, defaultdict

import numpy as np

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import normalized
from screening.prepare import DATA, Sampler, need
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import retired_matched, retired_tandem, scratch_data
from . import study_tandem as prior
from . import tandem_data as data
from .long_panel import grams
from .run import verify
from .study_joint import parent

RUN = ROOT / 'runs/rival-2027-01-02'
REPORT = ROOT / 'reports' / RUN.name
PARENT = prior.RUN / '351m'
FOLDER = PARENT / 'checkpoint-0002108'
RECEIPT = prior.REPORT / 'aggregate.json'
PHASE = prior.PHASE
RECIPE = dict(
    prior.RECIPE,
    seconds=4200,
    active_seconds=900,
    panel_seed=27010211,
    rival_penalty=0.5,
    restore='351m/checkpoint-0002108',
    parent_step=2108,
    parent_tokens=3523049,
    parent_plan='2534f084e5c84bf5a94fe1c42be0efe2261eaed0a9ee3cdbcfa22a38dd50cba4',
)
FILES = [*prior.FILES, 'diagnostic.json']


def worker(phase):
    need(phase == PHASE, 'Invalid phase')
    return 'fastcycle.rival_worker'


def inputs(run):
    need(run == RUN and run.resolve() == run, 'Invalid directory')
    return [
        *prior.inputs(prior.RUN),
        prior.RUN / 'plan.json',
        prior.REPORT / 'preparation.json',
        ROOT / 'fastcycle/study_tandem.py',
        ROOT / 'fastcycle/retired_tandem.py',
        ROOT / 'fastcycle/rival_worker.py',
        REPORT / 'PROTOCOL.md',
        RECEIPT,
        PARENT / 'latest.json',
        *(FOLDER / p for p in ('model.safetensors', 'optimizer.npz', 'state.json', 'model_config.json')),
        *(run / p for p in FILES),
    ]


def validate_parent():
    result = read(RECEIPT)
    track = result['tracks']['351m']
    need(
        result['advance']['351m']
        and result['plan_sha256'] == RECIPE['parent_plan']
        and read(PARENT / 'latest.json') == {'checkpoint': FOLDER.name}
        and not (PARENT / 'best.json').exists()
        and track['checkpoint'] == FOLDER.name
        and track['step'] == RECIPE['parent_step']
        and track['tokens'] == RECIPE['parent_tokens'],
        'Bad 351M parent',
    )
    for p in ('model.safetensors', 'optimizer.npz', 'state.json', 'model_config.json'):
        need(
            (FOLDER / p).resolve() == FOLDER / p and sha(FOLDER / p) == track['hashes'][p],
            'Changed 351M parent',
        )
    return read(FOLDER / 'state.json')


class Trace:
    """Track original row offsets, including the first draw that did not fit."""

    def __init__(self, index, offsets):
        self.index = index
        self.offsets = offsets
        self.drawn = set()

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        self.drawn.add(int(self.offsets[i]))
        return self.index[i]


def diagnostics():
    rows = set()
    for folder in (None, scratch_data.RUN, prior.RUN):
        if folder is None:
            dev = Sampler(DATA, 'dev', 991, 1024)
            offsets = {k: range(len(v)) for k, v in dev.indices.items()}
        else:
            dev = scratch_data.sampler(folder, 'dev', 991)
            with np.load(folder / 'keep.npz', allow_pickle=False) as archive:
                offsets = {s: np.flatnonzero(archive[s + '.dev']) for s in dev.names}
        for name in dev.names:
            trace = Trace(dev.indices[name], offsets[name])
            dev.indices[name] = trace
            for _ in range(2):
                dev.batch(2, name)
            rows.update((name, i) for i in trace.drawn)
    return rows


def blocked_rows(rows, diagnostics, retired, practice, external, stems):
    groups, prompts, bodies = map(set, retired)
    stems = set(stems)
    found = []
    for name, i, r in rows:
        if (name, i) in diagnostics:
            p = r['prompt']
            groups.add(r['group'])
            prompts.add(normalized(p))
            found.append([r['group'], p])
            if b := data.body_key(p):
                bodies.add(b)
            if name in data.SOURCES and (stem := data.identity(p)):
                stems.add(stem)
    need(len(found) == len(diagnostics), 'Unresolved diagnostic draws')
    for name, i, r in rows:
        p = r['prompt']
        if (
            normalized(p) in prompts
            or data.body_key(p) in bodies
            or (name in data.SOURCES and data.identity(p) in stems)
            or not external.isdisjoint(grams(p))
            or not external.isdisjoint(grams(r['answer']))
        ):
            groups.add(r['group'])
    groups.update(practice.blocked_groups((r['group'], r['prompt']) for _, _, r in rows))
    return groups, found


def draw(run, tok):
    retired, practice, stems = retired_tandem.exclusions()
    external = retired_matched.exclusions()
    offsets = Counter()
    rows = []
    for r in data.records(run):
        if r['split'] == 'dev':
            s = r['source']
            rows.append((s, offsets[s], r))
            offsets[s] += 1
    need(len(rows) == data.SPLITS['dev'], 'Incomplete development scan')
    blocked, diagnostic = blocked_rows(rows, diagnostics(), retired, practice, external, stems)
    candidates = []
    refs = defaultdict(set)
    with np.load(run / 'keep.npz', allow_pickle=False) as archive:
        masks = {s: archive[s + '.dev'] for s in offsets}
    need(all(len(masks[s]) == n for s, n in offsets.items()), 'Invalid mask alignment')
    for s, i, r in rows:
        if s not in data.SOURCES or not masks[s][i] or r['group'] in blocked:
            continue
        p = r['prompt']
        item = data.parse_options(p)
        if not item or not 4 <= len(item.texts) <= 8 or data.quality(item):
            continue
        target = item.target(r['answer'])
        if target is None:
            continue
        stem = normalized(item.stem)
        key = (stem, tuple(sorted(map(normalized, item.texts))))
        refs[key].add(normalized(item.texts[target]))
        candidates.append((s, r['group'], p, target, key))
    random.Random(RECIPE['panel_seed']).shuffle(candidates)
    used = set()
    counts = Counter()
    panel = []
    for s, g, p, y, key in candidates:
        keys = {('group', g), ('prompt', normalized(p)), ('stem', key[0])}
        if b := data.body_key(p):
            keys.add(('body', b))
        if counts[s] >= 64 or not used.isdisjoint(keys) or len(refs[key]) != 1 or not key[0]:
            continue
        if data.encode_options(tok, data.parse_options(p)):
            used.update(keys)
            counts[s] += 1
            panel.append((s, g, p, y))
    need(len(panel) >= 200 and len(counts) >= 5, 'Insufficient independent panel')
    return panel, diagnostic


def prepare(run):
    need(run == RUN, 'Wrong run')
    plan = verify(prior, prior.RUN, RECIPE['parent_plan'])
    validate_parent()
    for p in ('keep.npz', 'training.json'):
        shutil.copyfile(prior.RUN / p, run / p)
        need(sha(run / p) == plan['inputs'][str(prior.RUN / p)], 'Training data changed')
    panel, diagnostic = draw(run, load_tokenizer(parent()))
    coverage = {k: plan['coverage'][k] for k in ('dev', 'train', 'choice_train')}
    coverage.update(
        items=len(panel), choice_dev=Counter(s for s, _, _, _ in panel), diagnostic_rows=len(diagnostic)
    )
    write(run / 'retire.json', [[g, p] for _, g, p, _ in panel])
    write(run / 'diagnostic.json', diagnostic)
    write(run / 'requests.json', [p for _, _, p, _ in panel])
    write(run / 'labels.json', [[s, y] for s, _, _, y in panel])
    write(run / 'coverage.json', coverage)
    return coverage
