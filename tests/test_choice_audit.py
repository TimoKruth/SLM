import json
from types import SimpleNamespace

import mlx.core as mx
import pytest

from fastcycle.choice_details import annotated, describe
from fastcycle.joint_batch import batch
from fastcycle.packed import packed
from tools.choice_audit import OUT, check


def test_margin_uses_display_coordinates_and_mean():
    assert describe([[1, 0, 2], [6, 0, 1]], 3) == dict(selected=0, runner_up=2, margin=2, order_agrees=False)
    assert describe([[1, 1], [0, 0]], 2)['margin'] == 0
    with pytest.raises(ValueError):
        describe([[1, float('nan')], [3, 2]], 2)


@pytest.mark.parametrize('answer', [batch, packed])
def test_no_extra_forward_and_restore_request_order(answer):
    calls = []

    def rank(ids, ends):
        calls.append(ids.shape)
        return mx.array(
            [
                [0, 1, -1, 0, 0, 0, 0, 0],
                [1, 2, -1, 0, 0, 0, 0, 0],
                [1, 0, 0, 0, 0, 0, 0, 0],
                [3, 2, 0, 0, 0, 0, 0, 0],
            ]
        )

    model = SimpleNamespace(rank=rank, backbone=None, read=None)
    tok = SimpleNamespace(encode=lambda text: SimpleNamespace(ids=[1] * len(text)))
    prompts = ['A long question here?\nA. left\nB. right', 'Q?\nA. a\nB. b\nC. c']
    args = (model, tok, prompts, lambda: None)
    answers = annotated(answer, *args)
    assert len(calls) == 1
    assert [r.pop('choice_details')['selected'] for r in answers] == [0, 1]
    assert answers == answer(*args)


def test_published_counts_match_parent_and_reject_inconsistent_buckets():
    d = json.loads(OUT.read_bytes())
    check(d)
    d['models']['shared']['gap']['wide']['hits'] -= 1
    with pytest.raises(ValueError, match='total'):
        check(d)


def test_concordance_excludes_cross_source_and_uninformative_pairs():
    from tools.choice_pairs import compare, report

    def item(source, size, correct, gap, order='agree'):
        return dict(source=source, n=size, correct=correct, margin=gap, order=order)

    data = compare(
        [
            item('A', 2, True, 2),
            item('A', 2, False, 2, 'disagree'),
            item('A', 2, False, 1),
            item('A', 4, True, 0),
            item('B', 2, False, 10),
        ]
    )
    assert data['pooled']['gap'] == [1, 1]
    result = report(data['strata'])
    assert result['questions'] == 3 and result['pairs'] == 2
    assert result['gap']['pooled'] == result['agreement']['macro'] == 0.75
    assert report(data['strata'][1:])['gap']['pooled'] is None


def test_pair_evidence_reconciles_source_totals_and_order():
    from tools import choice_pairs

    saved = json.loads(choice_pairs.FILE.read_bytes())
    choice_pairs.check(saved)
    item = saved['models']['shared']['strata'][0]
    item['gap'][0] = 100000
    with pytest.raises(ValueError, match='Invalid pair'):
        choice_pairs.check(saved)
    item['hits'] += 1
    with pytest.raises(ValueError, match='Source totals'):
        choice_pairs.check(saved)
