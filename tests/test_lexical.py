from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from fastcycle import lexical, study_lexical
from fastcycle.lexical_worker import safe
from fastcycle.options import parse_options


@pytest.mark.parametrize(
    'prompt',
    [
        'Question: A cat is asleep. Where?\nA. on a sofa\nB. at sea\nC. in rain',
        'Classify the hypothesis as entailment, neutral, or contradiction.\n\nPremise: The cat is here.\nHypothesis: No cats are here.',
        'Read this and answer yes or no.\n\nThere is a bird.\nQuestion: Is there a bird?',
    ],
)
def test_features_are_equivariant_to_option_order(prompt):
    item = parse_options(prompt)
    x = list(lexical.features(item))
    y = list(lexical.features(replace(item, texts=item.texts[::-1], answers=item.answers[::-1])))
    for (a, b), (c, d) in zip(x, y[::-1], strict=True):
        assert np.array_equal(a, c) and np.array_equal(b, d) and len(a) > 0
        assert np.isfinite(b).all() and len(set(a)) == len(a)


def test_sparse_derivative_matches_dense_loss_with_shared_features():
    def row(*values):
        return np.array([i for i, _ in values]), np.array([x for _, x in values])

    items = [
        ([row((1, 0.5), (2, -1)), row((0, 2.0), (2, 0.5))], 0),
        ([row((1, 1.0)), row((2, 0.3)), row((0, -1.0))], 2),
    ]
    w = np.array([0.22, 0.14, -0.91])
    indices, grad, average = lexical.gradient(w, items)

    def loss(weights):
        result = 0
        for group, target in items:
            values = [np.sum(weights[ix] * x) for ix, x in group]
            result += np.log(np.exp(values).sum()) - values[target]
        return result

    assert average == pytest.approx(loss(w) / 2)
    for i, g in zip(indices, grad, strict=True):
        eps = np.eye(3)[i] * 1e-5
        assert g == pytest.approx((loss(w + eps) - loss(w - eps)) / 2e-5)
    lexical.update(w, np.full_like(w, 0.1), items, 0.12)
    assert loss(w) < 2 * average
    with pytest.raises(ValueError, match='Invalid label'):
        lexical.gradient(w, [(items[0][0], 2)])


def test_exclude_conflicts_across_permutations_and_retired_groups():
    def option(q, a, b, target, group='train'):
        return ('arc', f'{q}?\nA. {a}\nB. {b}', target, group)

    examples = [
        option('A', 'bird', 'red', 'bird'),
        option('A', 'red', 'bird', 'red'),
        option('B', 'cat', 'blue', 'blue'),
        option('B', 'blue', 'cat', 'blue'),
        option('C', 'bat', 'green', 'green', 'retired'),
        option('D', 'bat', 'green', 'absent'),
    ]
    counts = Counter()
    rows = list(study_lexical.training(examples, ({'retired'}, set(), set()), set(), counts))
    assert len(rows) == 1 and rows[0]['target'] == 1
    assert counts == dict(ambiguous=2, duplicates=1, retired=1, unusable=1)


def test_blend_scales_and_first_tie():
    assert lexical.decisions([[2, 0], [0, 2]], [0, 1]) == dict(control=0, lexical=1, half=1, full=1)
    assert lexical.decisions([[2, 0], [1, 1]], [0, 1.5]) == dict(control=0, lexical=1, half=0, full=1)
    with pytest.raises(ValueError):
        lexical.decisions([[2, 0], [0, 2]], [0, np.nan])


def test_guard_keeps_cpu_admission_and_stop_distinct():
    row = dict(
        ac=True, continuous=True, normal=True, samples=6, seconds=270, percent=25, delta_points=1, flow_w=1
    )
    assert safe(row, True)
    assert safe(row | {'percent': 21}, False)
    for key, value in [('percent', 20), ('ac', False), ('normal', False), ('samples', 3), ('flow_w', -6)]:
        assert not safe(row | {key: value}, True) and not safe(row | {key: value}, False)
    for key, value in [('percent', 24), ('delta_points', -1), ('flow_w', -3)]:
        assert not safe(row | {key: value}, True)


def test_reservoir_discards_exact_boundary_and_matches_uniform_draws():
    import random
    from types import SimpleNamespace

    from fastcycle.bounded_pool import offer

    pool = []
    for i in range(1, 5):
        offer(pool, i, i, 3, SimpleNamespace(randrange=lambda n: n - 1))
    assert pool == [1, 2, 3]
    rng = random.Random(30124000)
    independent = random.Random(30124000)
    for n in range(5, 5000):
        i = independent.randrange(n)
        old = pool.copy()
        offer(pool, n, n, 3, rng)
        if i < 3:
            old[i] = n
        assert pool == old and len(pool) == 3
    with pytest.raises(ValueError, match='state'):
        offer(pool + [99], 5000, 5000, 3, rng)


def test_published_pool_counts_match_frozen_code():
    import json

    from tools.reservoir_audit import OUT, check

    saved = json.loads(OUT.read_bytes())
    check(saved)
    saved['source']['snli']['sampled'] += 1
    with pytest.raises(ValueError, match='counts'):
        check(saved)
