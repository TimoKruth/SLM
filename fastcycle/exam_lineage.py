"""Reconcile sampled tokens to original train rows and check holdout group boundaries."""

import json
from collections import Counter, defaultdict

import numpy as np

from benchmark_eval.storage import sha
from screening.prepare import DATA, Sampler, encode, fingerprint, need, original_inputs, verify_inputs
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from .study_exam import TRAIN
from .study_transfer import RECIPE, parent


def reconcile():
    verify_inputs(original_inputs())
    path = TRAIN / 'train.npy'
    plan = read(TRAIN / 'plan.json')
    need(sha(path) == plan['inputs'][str(path)] and plan['recipe'] == RECIPE, 'Wrong training input')
    ids, mask = np.load(path, allow_pickle=False)
    tok = load_tokenizer(parent())
    sampler = Sampler(DATA, 'train', RECIPE['seed'])
    eligible = {s: np.flatnonzero(idx[:, 1] <= RECIPE['length']) for s, idx in sampler.indices.items()}
    draw = defaultdict(list)
    for i, src in enumerate(sampler.rng.choice(sampler.names, len(ids), p=sampler.probs).tolist()):
        pool = eligible[src]
        draw[src, int(pool[sampler.rng.integers(len(pool))])].append(i)
    count = Counter()
    groups = set()
    pairs = set()
    held_groups = set()
    held_pairs = set()
    checked = 0
    for filename in ['records.jsonl', 'confirmation.jsonl']:
        with (DATA / filename).open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['split'] != 'train':
                    held_groups.add(row['group'])
                    held_pairs.add(fingerprint(row['prompt'], row['answer']))
                    continue
                need(
                    row['original_split'] == 'train' and filename == 'records.jsonl',
                    'Unexpected training record',
                )
                src = row['source']
                positions = draw.get((src, count[src]))
                count[src] += 1
                if not positions:
                    continue
                groups.add(row['group'])
                pairs.add(fingerprint(row['prompt'], row['answer']))
                raw = encode(tok, row['prompt'], row['answer'])
                first = raw.index(tok.token_to_id('<answer>')) + 2
                for pos in positions:
                    need(
                        ids[pos, : len(raw)].tolist() == raw and not ids[pos, len(raw) :].any(), 'Token drift'
                    )
                    active = np.flatnonzero(mask[pos])
                    need(active.tolist() == list(range(first, len(raw) - 1)), 'Target mask drift')
                    checked += 1
    need(checked == len(ids) == RECIPE['updates'] * RECIPE['batch'], 'Incomplete reconstruction')
    need(groups.isdisjoint(held_groups) and pairs.isdisjoint(held_pairs), 'Overlap with held records')
    return dict(
        records=checked,
        unique_rows=len(draw),
        unique_groups=len(groups),
        unique_prompt_answers=len(pairs),
        held_groups=len(held_groups),
        held_prompt_answers=len(held_pairs),
        overlapping_groups=0,
        overlapping_prompt_answers=0,
        train_sha256=sha(path),
    )


if __name__ == '__main__':
    print(json.dumps(reconcile(), indent=2, sort_keys=True))
