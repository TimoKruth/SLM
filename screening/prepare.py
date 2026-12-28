"""Build paired, private, immutable batches without loading MLX or executing a campaign."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from benchmark_eval.pilot import DEV, DEV_SHA256, MODEL
from benchmark_eval.storage import sha, write
from benchmark_eval.tasks import load_tasks
from prompt_study.policy import CHOICE_SOURCES, options, reference
from prompt_study.study import CHECKPOINT, CHECKPOINT_SHA256
from slm.artifacts import resolve_model, validate_weights
from slm.breadth import BENCHMARK47_FAMILIES, sampling_weights
from slm.data import Sampler
from tools.inspect_math_targets import PLAN_HASH, target

from .policy import PROMPTS, layout, question

ARMS = 'ABCD'
UPDATES = 1000
SEED = 20261229
DATA = DEV.parent
MATH = set(BENCHMARK47_FAMILIES['mathematics'])
LABELS = {
    'boolq',
    'multirc',
    'mrpc',
    'qqp',
    'wic',
    'wsc',
    'quarel',
    'snli',
    'multinli',
    'anli',
    'scitail',
    'cb',
}
RECIPE = dict(
    arms=ARMS,
    steps=UPDATES,
    seed=SEED,
    batch_size=2,
    context=1024,
    output=256,
    warmup=100,
    lr=3e-5,
    wall_seconds=10800,
    task_seconds=60,
    monitoring='light',
    prompts=list(PROMPTS),
    split='dev',
    automatic_retry=False,
    automatic_adoption=False,
)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def original_inputs():
    plan = MODEL.parent / 'plan.json'
    need(sha(plan) == PLAN_HASH, 'Original plan mismatch')
    return json.loads(plan.read_bytes())['inputs']


def verify_inputs(inputs):
    for name, digest in inputs.items():
        path = Path(name)
        need(not path.is_symlink() and sha(path) == digest, 'Input changed: ' + path.name)


def fingerprint(prompt, answer):
    return hashlib.sha256((prompt + '\0' + answer).encode()).digest()


def draws(sampler):
    """Match the original sampler, including its first rejected draw in each sequence."""
    for _ in range(UPDATES * 2):
        name = str(sampler.rng.choice(sampler.names, p=sampler.probs))
        used = 0
        selected = []
        index = sampler.indices[name]
        for _ in range(128):
            i = int(sampler.rng.integers(len(index)))
            length = int(index[i, 1])
            if used + length > 1025:
                break
            used += length
            selected.append(i)
        need(selected, 'Empty packed sequence')
        yield name, selected


def convert(row):
    source = row['source']
    task = dict(
        source=source,
        prompt=row['prompt'].strip(),
        reference=row['answer'].strip(),
        legacy=row,
        kind='legacy_proxy',
    )
    if source in MATH:
        short = target(task)
    elif source in CHOICE_SOURCES:
        view = layout(task)
        index = reference(view)
        short = view['prompt'].rstrip().splitlines()[-len(options(view)) + index][2:].strip()
    elif source in LABELS:
        short = task['reference']
        allowed = (
            {'yes', 'no'}
            if source in {'boolq', 'multirc', 'mrpc', 'qqp', 'wic', 'wsc'}
            else {'A', 'B'}
            if source == 'quarel'
            else {'entailment', 'contradiction', 'neutral'}
        )
        need(short in allowed, 'Unknown classification label')
    else:
        return None
    if not short or '\n' in short:
        return None
    return question(task, 'revised'), short


def encode(tok, prompt, answer):
    return tok.encode('<bos><question>\n' + prompt + '\n<answer>\n' + answer + '<eos>\n').ids


def validate_pool(tok, sampler, selected):
    """Index holdouts for exclusion only. Do not select or grade any confirmation examples."""
    held_groups = set()
    held_pairs = set()
    indices = Counter()
    counts = defaultdict(Counter)
    variants = {}
    seen = {}
    collisions = set()
    groups = {}
    original_pairs = set()
    examples = defaultdict(list)
    for name in ('confirmation.jsonl', 'records.jsonl'):
        with (DATA / name).open() as stream:
            for line in stream:
                row = json.loads(line)
                need(row['original_split'] == 'train', 'Wrong original partition')
                key = fingerprint(row['prompt'], row['answer'])
                if row['split'] != 'train':
                    need(
                        row['split'] == ('dev' if name == 'records.jsonl' else 'confirmation'),
                        'Unexpected holdout',
                    )
                    held_groups.add(row['group'])
                    held_pairs.add(key)
                    continue
                need(name == 'records.jsonl', 'Unexpected training partition')
                source = row['source']
                index = indices[source]
                indices[source] += 1
                original_pairs.add(key)
                identity = (source, index)
                if source not in MATH and identity not in selected:
                    continue
                start, n = sampler.indices[source][index]
                ids = encode(tok, row['prompt'], row['answer'])
                need(ids == sampler.tokens[source][start : start + n].tolist(), 'Record/token mismatch')
                groups[identity] = row['group']
                if source not in MATH | CHOICE_SOURCES | LABELS:
                    continue
                stats = counts[source]
                stats['checked'] += 1
                try:
                    pair = convert(row)
                except (KeyError, ValueError, IndexError):
                    pair = None
                if pair is None:
                    stats['unresolved'] += 1
                    continue
                prompt, short = pair
                new = encode(tok, prompt, short)
                if len(new) > 1024 or len(tok.encode(short).ids) > 64:
                    stats['over_limit'] += 1
                    continue
                need(
                    new.count(tok.token_to_id('<eos>')) == 1 and new[-2] == tok.token_to_id('<eos>'),
                    'Invalid EOS',
                )
                need(
                    tok.decode(new, skip_special_tokens=False)
                    == '<bos><question>\n' + prompt + '\n<answer>\n' + short + '<eos>\n',
                    'Lossy conversion',
                )
                stats['candidates'] += 1
                new_key = fingerprint(prompt, short)
                if new_key in seen:
                    collisions.add(new_key)
                seen[new_key] = identity
                if identity in selected:
                    variants[identity] = (new_key, new)
                    if len(examples[source]) < 3:
                        examples[source].append(dict(answer=row['answer'], short=short, prompt=prompt))
    need(all(indices[s] == len(sampler.indices[s]) for s in sampler.names), 'Index coverage mismatch')
    need(
        not original_pairs.intersection(held_pairs) and not held_groups.intersection(groups.values()),
        'Partition overlap',
    )
    disallowed = collisions | held_pairs | original_pairs
    for key, identity in seen.items():
        if key in disallowed:
            counts[identity[0]]['excluded_keys'] += 1
    safe = {k: ids for k, (key, ids) in variants.items() if key not in disallowed}
    return safe, counts, examples


def pack(records, arm, eos):
    """Same record boundaries between sequences. Only the causal tail is padded."""
    base = sum(len(ids) for ids, _ in records)
    need(1 <= base <= 1025, 'Invalid sequence size')
    ids = []
    weights = []
    changed = skipped = 0
    for raw, variant in records:
        if variant is not None and arm != 'A':
            if base + len(variant) - len(raw) <= 1025:
                base += len(variant) - len(raw)
                raw = variant
                changed += 1
            else:
                variant = None
                skipped += 1
        ids.extend(raw)
        weights.extend([1] * len(raw))
        if arm == 'D' and variant is not None:
            need(raw[-2] == eos, 'Missing terminal EOS')
            weights[-2] = 2
    return ids, weights, changed, skipped


def batches(run, tok, sampler, sequence_list, safe):
    # Assign alternating eligible occurrences before checking available space.
    occurrences = Counter()
    stats = {arm: defaultdict(Counter) for arm in ARMS}
    arrays = {arm: np.zeros((2, 2 * UPDATES, 1025), dtype=np.uint16) for arm in ARMS}
    for pos, (source, indices) in enumerate(sequence_list):
        records = []
        for i in indices:
            start, n = sampler.indices[source][i]
            raw = sampler.tokens[source][start : start + n].tolist()
            variant = safe.get((source, i))
            if variant is not None:
                occurrences[source] += 1
                if occurrences[source] % 2 == 0:
                    variant = None
            records.append((raw, variant))
        for arm in ARMS:
            items = records if arm in 'CD' or source in MATH else [(raw, None) for raw, _ in records]
            ids, weights, changed, skipped = pack(items, arm, tok.token_to_id('<eos>'))
            arrays[arm][:, pos, : len(ids)] = [ids, weights]
            stats[arm][source].update(
                sequences=1,
                records=len(records),
                tokens=len(ids) - 1,
                changed=changed,
                packing_fallback=skipped,
                extra_eos=weights.count(2),
            )
    need(np.array_equal(arrays['C'][0], arrays['D'][0]), 'EOS arm input drift')
    for arm, a in arrays.items():
        np.save(run / f'{arm}.npy', a, allow_pickle=False)
    return stats


def development(tok):
    tasks = load_tasks(DEV)
    lengths = []
    scored = 0
    for t in tasks:
        if t['kind'] != 'external':
            reference(layout(t))
            scored += 1
        for style in PROMPTS:
            prompt = question(t, style)
            lengths.append(len(tok.encode('<bos><question>\n' + prompt + '\n<answer>\n').ids))
    need(len(tasks) == 1269 and scored == 1064 and max(lengths) <= 768, 'Development coverage changed')
    return dict(tasks=len(tasks), scored=scored, unscored=len(tasks) - scored, max_prompt=max(lengths))


def build(run):
    originals = original_inputs()
    verify_inputs(originals)
    need(sha(CHECKPOINT) == CHECKPOINT_SHA256 and sha(DEV) == DEV_SHA256, 'Wrong model or suite')
    files = resolve_model(MODEL, CHECKPOINT.parent.name)
    need(
        validate_weights(files) == 97536768 and sha(files.tokenizer) == sha(DATA / 'tokenizer.json'),
        'Model drift',
    )
    tok = Tokenizer.from_file(str(files.tokenizer))
    coverage = development(tok)
    run.mkdir(mode=0o700, parents=True, exist_ok=False)
    sampler = Sampler(DATA, 'train', SEED)
    need(
        sampler.weights == sampling_weights(sampler.names, families=BENCHMARK47_FAMILIES),
        'Sampler weights changed',
    )
    sequences = list(draws(sampler))
    selected = {(s, i) for s, indices in sequences for i in indices}
    safe, counts, examples = validate_pool(tok, sampler, selected)
    stats = batches(run, tok, sampler, sequences, safe)
    write(run / 'review.json', examples)
    write(run / 'draws.json', sequences)
    write(run / 'coverage.json', dict(development=coverage, validation=counts, training=stats))
    print(
        json.dumps(
            dict(
                development=coverage,
                training={a: sum(stats[a].values(), Counter()) for a in ARMS},
                math={s: counts[s] for s in MATH},
            ),
            indent=2,
        )
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    build(parser.parse_args().run.resolve())
