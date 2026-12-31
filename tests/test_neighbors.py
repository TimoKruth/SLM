import pytest

from fastcycle import neighbor_pool as pool
from fastcycle import study_neighbors as study
from tools import cycle_health


def build(n):
    rows = []
    for i in range(n):
        q = f'Which chapter{i // 2} volume{i // 2} includes entry{i}?'
        rows.append(dict(group=str(i), answer=f'Writer{i}', questions=[q, q, pool.PREFIX + q]))
    return rows


def test_no_shared_group_or_answer_and_lexical_threshold():
    rows = build(192)
    result, summary = pool.select(rows)
    assert pool.select(rows)[0] == result
    assert summary['pairs'] == summary['edges'] == 96
    assert summary['minimum'] == summary['maximum'] == 0.6
    for fold in 'ab':
        half = study.half(result, fold)
        for k in range(3):
            for i, j in study.data.matching(k):
                a, b = (pool.terms(half[x]['questions'][0]) for x in (i, j))
                assert (pool.similarity(a, b) >= 0.4) == (k == 2)
    for field in ('answer', 'group'):
        bad = build(192)
        bad[1][field] = bad[0][field]
        with pytest.raises(ValueError, match='Insufficient'):
            pool.select(bad)
    rows[0]['answer'] = 'volume12'
    with pytest.raises(ValueError, match='Insufficient'):
        pool.select(rows)


def test_keys_need_a_rare_shared_term_and_different_sets():
    x = [{'alpha', 'beta', str(i)} for i in range(101)]
    assert not pool.edges(x)
    assert pool.edges(x[:2]) == [(0, 1)]
    assert not pool.edges([x[0], x[0]])


def test_reader_and_balanced_arms():
    reader = cycle_health.reader(study.ROOT / '.agents/skills/read-training-status/scripts/status.py')
    assert reader.planned_updates(dict(module=study.__name__, recipe=study.RECIPE)) == 9216
    for i, name in enumerate(study.ARMS):
        state = dict(phase=study.PHASE)
        reader.learning_progress(state, dict(arm=name, step=i * 384 + 1))
        assert state['training_tags']['arm'] == name
        reader.learning_progress(state, dict(stage='probe', completed=8, total=1152))
        assert state['evaluation_tags']['arm'] == 'all'
        seed, fold, rare, double = study.spec(name)
        assert seed == 311261 + i // 4 and rare == double and study.key(name) == (fold if rare else None)
