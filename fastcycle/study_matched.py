"""A locked, equal-exposure comparison of the two causal snapshots."""

import secrets
from collections import Counter
from types import SimpleNamespace

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha, write
from screening.prepare import need
from slm.artifacts import ModelFiles, load_tokenizer, resolve_model, validate_weights
from tools.screen_report import check_weights, read

from . import matched_panel as panel
from . import study_hundred as train
from .run import inputs as freeze
from .study_blind import delta

RUN = ROOT / 'runs/matched-2027-01-01'
REPORT = ROOT / 'reports/matched-2027-01-01'
SMALL = ROOT / 'runs/fresh47-97m-2026-09-16/model/token-100000000'
SMALL_DIGEST = 'd9a2750af85b4e8e8d37176f5c27db72695b5a963c08f1ec10f83a61a9a3827f'
PHASE = 'matched'
ARMS = ['98m', '197m']
RECIPE = dict(
    seconds=3600,
    phases=[PHASE],
    arms=ARMS,
    subject_quota=panel.QUOTA,
    subjects=list(panel.SUBJECTS),
    limit=panel.LIMIT,
    external=panel.source.DIGEST,
    primary='mean_log_probability_with_eos',
    control=SMALL_DIGEST,
    bootstrap=10000,
)


def worker(phase):
    need(phase == PHASE, 'Invalid benchmark')
    return 'fastcycle.matched_worker'


def models():
    small = ModelFiles(
        SMALL, SMALL / 'best.safetensors', read(SMALL / 'config.json')['model'], SMALL / 'tokenizer.json'
    )
    return dict(zip(ARMS, [small, resolve_model(train.RUN)], strict=True))


def fixed(run):
    need(run == RUN and run.resolve() == run, 'Invalid directory')
    return [
        *train.inputs(train.RUN),
        train.RUN / 'results.json',
        train.RUN / 'model/latest.json',
        train.RUN / 'plan.json',
        train.REPORT / 'training.json',
        REPORT / 'PROTOCOL.md',
        panel.source.SOURCE,
        SMALL / 'snapshot.json',
        SMALL / 'best.safetensors',
        SMALL / 'config.json',
        SMALL / 'tokenizer.json',
        *resolve_model(train.RUN).inputs,
        *(
            ROOT / 'fastcycle' / (name + '.py')
            for name in (
                'matched_worker',
                'matched_panel',
                'study_hundred',
                'study_blind',
                'support_panel',
                'selection',
                'select_worker',
                'decoding',
                'adapter',
            )
        ),
    ]


def inputs(run):
    return fixed(run) + [run / 'requests.json', run / 'selection.json', run / 'lock.json']


def prepare(run):
    files = models()
    receipt = read(train.REPORT / 'training.json')
    sizes = {}
    for arm, f in files.items():
        check_weights(f.weights)
        sizes[arm] = validate_weights(f)
    need(sizes == {'98m': 97536768, '197m': 196648704}, 'Unexpected model size')
    small, large = files.values()
    need(
        sha(small.weights) == SMALL_DIGEST and sha(large.weights) == receipt['checkpoint']['weights_sha256'],
        'Wrong weights',
    )
    need(
        sha(small.tokenizer) == sha(large.tokenizer) == sha(train.PARENT / 'tokenizer.json'),
        'Tokenizer mismatch',
    )
    snap = read(SMALL / 'snapshot.json')
    need(
        snap['target_tokens'] == train.TARGET and snap['tokens'] == 100000715 and snap['step'] == 54707,
        'Wrong control exposure',
    )
    need(receipt['tokens'] == 100001612 and receipt['steps'] == 54691, 'Wrong candidate exposure')
    need(read(train.RUN / 'status.json')['status'] == 'completed', 'Incomplete training')
    policy = SimpleNamespace(__file__=__file__, inputs=fixed)
    lock = freeze(policy, run)
    write(run / 'lock.json', lock)
    seed = secrets.token_hex(32)
    rows, info = panel.draw(load_tokenizer(small), seed)
    write(run / 'selection.json', dict(seed=seed, indices=[i for i, _, _ in rows]))
    write(run / 'requests.json', [p for _, _, p in rows])
    need(lock == freeze(policy, run), 'Changed inputs during draw')
    return dict(
        draw=info,
        parameters=sizes,
        weights={k: sha(f.weights) for k, f in files.items()},
        tokens={'98m': snap['tokens'], '197m': receipt['tokens']},
    )


def generated_choice(prompt, out):
    if out['cutoff']:
        return None
    text = ' '.join(out['text'].casefold().split())
    options = panel.parse_options(prompt).texts
    matches = {i for i, v in enumerate(options) if ' '.join(v.casefold().split()) == text}
    if text in ('a', 'b', 'c', 'd'):
        matches.add('abcd'.index(text))
    return next(iter(matches)) if len(matches) == 1 else None


def summarize(subjects, labels, predictions):
    hits = {arm: [int(a == b) for a, b in zip(predictions[arm], labels, strict=True)] for arm in ARMS}
    paired = delta(subjects, *hits.values())
    table = {}
    for i, s in enumerate(subjects):
        table.setdefault(s, Counter()).update({'tasks': 1, **{k: h[i] for k, h in hits.items()}})
    macro = {arm: 100 * sum(v[arm] / v['tasks'] for v in table.values()) / len(table) for arm in ARMS}
    return dict(
        paired=paired,
        by_subject=table,
        macro_percent=macro,
        invalid={k: v.count(None) for k, v in predictions.items()},
    )


def score(run, coverage, guard):
    import pyarrow.parquet as pq

    from .selection import choose

    lock = read(run / 'locked.json')
    prompts = read(run / 'requests.json')
    require = coverage['draw']['tasks']
    need(len(prompts) == require and set(lock['journals']) == set(ARMS), 'Incomplete benchmark')
    ranks, greedy, cutoffs = {}, {}, {}
    for arm in ARMS:
        path = run / (arm + '.json')
        need(sha(path) == lock['journals'][arm], 'Changed journal')
        rows = read(path)
        need(len(rows) == require, 'Missing answers')
        ranks[arm] = []
        greedy[arm] = []
        for p, row in zip(prompts, rows, strict=True):
            need(
                len(row['scores']) == len(row['lengths']) == 4
                and min(row['lengths']) >= 2
                and 0 <= row['tokens'] <= panel.LIMIT
                and row['cutoff'] == (row['tokens'] == panel.LIMIT),
                'Malformed response',
            )
            ranks[arm].append(choose(row['scores'], row['lengths'], True))
            greedy[arm].append(generated_choice(p, row))
        cutoffs[arm] = sum(r['cutoff'] for r in rows)
    guard()
    need(sha(panel.source.SOURCE) == panel.source.DIGEST, 'Source drift')
    selection = read(run / 'selection.json')
    table = pq.read_table(panel.source.SOURCE, columns=['subject', 'question', 'choices'])
    indices = selection['indices']
    need(
        len(set(indices)) == len(indices) == require and min(indices) >= 0 and max(indices) < len(table),
        'Bad selection',
    )
    chosen = table.take(indices).to_pylist()
    subjects = [r['subject'] for r in chosen]
    need(
        [panel.source.question(r) for r in chosen] == prompts
        and Counter(subjects) == coverage['draw']['by_subject'],
        'Prompt mismatch',
    )
    guard()
    labels = pq.read_table(panel.source.SOURCE, columns=['answer'])['answer'].take(indices).to_pylist()
    need(all(type(v) is int and 0 <= v < 4 for v in labels), 'Bad key')
    ranking = summarize(subjects, labels, ranks)
    generation = summarize(subjects, labels, greedy)
    return dict(
        ranking=ranking,
        generation=generation,
        cutoffs=cutoffs,
        advantage=ranking['paired']['interval_pp'][0] > 0
        and ranking['macro_percent']['197m'] > ranking['macro_percent']['98m'],
    )
