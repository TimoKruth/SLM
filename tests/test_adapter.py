import pytest

from benchmark_eval.tasks import prompt_for
from fastcycle.adapter import displayed, final, predict, split_request
from fastcycle.calculation import perimeter, table
from fastcycle.campaign import load_study, start
from fastcycle.evidence import Evidence


def test_visible_text_only():
    task = dict(kind='legacy_proxy', prompt='A question?\nA. North\nB. South', source='arc', legacy={})
    request = prompt_for(task)
    assert prompt_for(dict(task, reference='North')) == request
    q, contract = split_request(request)
    assert contract and q == task['prompt']
    assert [x[1] for x in displayed(q)] == ['North', 'South']
    assert split_request(request + 'x') == (request + 'x', None)
    assert displayed('A. yes\nC. no') == []
    assert displayed('A. yes\nB. Yes') == []
    assert final('happy;calm', 'the emotion labels') == 'Final answer: happy,calm'
    assert final('a\nb', contract) == 'a\nb'


def test_frequency_and_units():
    question = 'Data\nTable:\nScore | Frequency\n1 | 2\n3 | 4\n6 | 3\n\nQuestion: '
    assert table(question + 'How many observations in total?') == '9'
    assert table(question + 'How many scored at least 3?') == '7'
    assert table(question + 'What is the median?') == '3'
    assert table(question + 'What is the range?') == '5'
    assert table(question + 'Estimate the probability of a loss.') is None
    ordinary = 'Data\nTable:\nRain | mm\nMay | 2.5\nJune | 4.5\nJuly | 9\n\nQuestion: '
    assert table(ordinary + 'What was the total for May and June?\nUnit: mm') == '7 mm'
    assert table(ordinary + 'What was the mode?') is None


@pytest.mark.parametrize('scale', [1, 2, 7, 19])
def test_polygon_renaming_and_scaling(scale):
    p = f'Find the perimeter of quadrilateral PQRS. PQ={scale * 3}, QR={scale * 4}, RS={scale * 6}.'
    assert perimeter(p) is None
    assert perimeter(p + ' PQ ⊥ QR, SR ⊥ RQ.') == str(18 * scale)
    assert perimeter(p + ' PQ ⊥ QR, SR ⊥ RQ, SP=1.') is None
    assert perimeter(f'Find the perimeter of triangle XZY. XZ={5 * scale}, YZ={12 * scale}, XZ ⊥ YZ.') == str(
        30 * scale
    )
    assert perimeter('Find the perimeter of triangle XYZ. XY=1, YZ=2, ZX=5.') is None


def test_train_evidence_and_abstention():
    evidence = Evidence(
        [('Largest mountain in Peru', 'Huascaran'), ('Which insect makes honey', 'bee')],
        [('When did it start?', '1980')] * 40,
    )
    assert evidence.answer('Answer this factual question.\nQuestion: Largest mountain in Peru?') == (
        'retrieval',
        'Huascaran',
    )
    assert evidence.answer('Answer this factual question.\nQuestion: Which ocean?') is None
    assert evidence.answer('Passage: In 1903 a ship sailed.\nQuestion: When did it sail?') == ('year', '1903')
    assert evidence.answer('Passage: From 1960 to 1970.\nQuestion: When did it start?') is None


def test_no_hidden_studies_or_budget_extension(tmp_path):
    with pytest.raises(ValueError):
        load_study('../anything')
    with pytest.raises(ValueError):
        start(load_study('study_adapter'), tmp_path, 'invalid', 901)


def test_tiny_adapter(saved_model):
    _, tok, model = saved_model
    prompt = prompt_for(dict(kind='legacy_proxy', source='arc', legacy={}, prompt='hello\nA. yes\nB. world'))
    result = predict(model, tok, prompt, Evidence([], []), lambda: None)
    assert result['method'] == 'choice' and result['answer'] == result['native']
    assert result['answer'] in ('Final answer: yes', 'Final answer: world')
