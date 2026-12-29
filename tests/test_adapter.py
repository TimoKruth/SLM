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


def test_assisted_request():
    from fastcycle.answer import assisted_request

    raw = assisted_request(dict(prompt='Pick one', choices=['Blue', 'Red']))
    assert split_request(raw)[0] == 'Pick one\nA. Blue\nB. Red'
    assert assisted_request(dict(prompt=raw)) == raw
    with pytest.raises(ValueError):
        assisted_request(dict(prompt=raw, choices=['Right', 'Left']))


def test_assistance_is_disclosed(saved_model):
    from types import SimpleNamespace

    from fastcycle.answer import assisted_answers

    _, tok, model = saved_model
    chat = SimpleNamespace(model=model, tokenizer=tok)
    rows = [dict(prompt='Find the perimeter of triangle ABC. AB=5, BC=6, CA=7.')]
    result = assisted_answers(chat, rows, lambda: None, Evidence([], []))[0]
    assert result['text'] == '18' and result['assistance'] == 'geometry'
    assert 'native' in result


def test_unseen_numeric_variants():
    """Randomized dimensions, vertex names, row counts and frequencies."""
    import random
    import string

    rng = random.Random(6721)
    for _ in range(100):
        a, b, c, d = rng.sample(string.ascii_uppercase, 4)
        m = rng.randint(3, 19)
        n = rng.randrange(1, m)
        width, delta, diagonal = 2 * m * n, m * m - n * n, m * m + n * n
        height = rng.randint(1, 80)
        q = (
            f'Compute the perimeter of quadrilateral {a}{b}{c}{d}. '
            f'{b}{a} = {height}, {c}{b}={width}, {d}{c}={height + delta}. '
            f'{a}{b} ⊥ {c}{b}, {b}{c} ⊥ {d}{c}.'
        )
        assert perimeter(q) == str(2 * height + delta + width + diagonal)
        entries = [rng.randint(0, 20) for _ in range(rng.randrange(3, 16))]
        cutoff = rng.randrange(len(entries))
        rows = '\n'.join(f'{i} | {v}' for i, v in enumerate(entries))
        prefix = f'Sample\nTable:\nRating | Frequency\n{rows}\n\nQuestion: '
        assert table(prefix + 'How many observations in total?') == str(sum(entries))
        assert table(prefix + f'How many scored above {cutoff}?') == str(sum(entries[cutoff + 1 :]))
