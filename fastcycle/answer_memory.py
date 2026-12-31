"""Small closed-set answer classifiers with an explicit reject option."""

import re
from collections import Counter

import numpy as np

ARMS = ('words', 'shared', 'combined')
RIDGE = 0.1
MIN_SCORE = 0.50
MIN_LEAD = 0.25


def words(text):
    return re.findall(r'\w+', text.casefold())


def vocabulary(training):
    return sorted({word for text in training for word in words(text)})


def counts(prompts, vocab):
    index = {token: j for j, token in enumerate(vocab)}
    matrix = np.zeros((len(prompts), len(index)))
    for i, prompt in enumerate(prompts):
        for token, count in Counter(words(prompt)).items():
            if token in index:
                matrix[i, index[token]] = count
    return matrix


def unit(matrix, center):
    x = matrix.astype(np.float64) - center
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(lengths == 0, 1, lengths)


def design(prompts, hidden, state):
    lexical = unit(counts(prompts, state['vocab']), state['word_mean'])
    shared = unit(hidden, state['shared_mean'])
    return dict(words=lexical, shared=shared, combined=np.hstack((lexical, shared)) / np.sqrt(2))


def fit(prompts, hidden, labels, classes):
    """The caller supplies only the taught prompts, contextual vectors and class indices."""
    target = np.eye(classes)[labels]
    vocab = vocabulary(prompts)
    state = dict(
        vocab=np.array(vocab),
        word_mean=counts(prompts, vocab).mean(axis=0),
        shared_mean=hidden.mean(axis=0, dtype=np.float64),
    )
    for name, x in design(prompts, hidden, state).items():
        dual = np.linalg.solve(x @ x.T + RIDGE * np.eye(len(x)), target)
        state[name] = x.T @ dual
    return state


def verify(prompts, hidden, labels, classes, state):
    """Check ridge optimality from frozen inputs without solving a second time."""
    vocab = vocabulary(prompts)
    if (
        list(state['vocab']) != vocab
        or not np.array_equal(state['word_mean'], counts(prompts, vocab).mean(axis=0))
        or not np.array_equal(state['shared_mean'], hidden.mean(axis=0, dtype=np.float64))
    ):
        raise ValueError('Center or vocabulary drift')
    target = np.eye(classes)[labels]
    for name, x in design(prompts, hidden, state).items():
        w = state[name]
        residual = x.T @ (x @ w - target) + RIDGE * w
        if not np.allclose(residual, 0, rtol=0, atol=1e-8):
            raise ValueError('Invalid ridge solution')


def decide(scores):
    if scores.ndim != 2 or scores.shape[1] < 2 or not np.isfinite(scores).all():
        raise ValueError('Invalid memory scores')
    winners = np.argmax(scores, axis=1)
    best = scores[np.arange(len(scores)), winners]
    second = np.partition(scores, -2, axis=1)[:, -2]
    return winners, (best >= MIN_SCORE) & (best - second >= MIN_LEAD)


def predict(prompts, hidden, state):
    return {name: x @ state[name] for name, x in design(prompts, hidden, state).items()}


def encode(model, tokenizer, prompts, guard, notify):
    """Mean-pool the frozen shared encoder. Never concatenate examples across attention masks."""
    import mlx.core as mx

    model.eval()
    chunks = []
    for i in range(0, len(prompts), 8):
        guard()
        seqs = [tokenizer.encode(q).ids for q in prompts[i : i + 8]]
        if not all(0 < len(seq) <= 1024 and 0 not in seq for seq in seqs):
            raise ValueError('Invalid memory prompt')
        width = max(map(len, seqs))
        ids = mx.array([seq + [0] * (width - len(seq)) for seq in seqs])
        h = model.features(ids)
        mask = (ids != 0)[:, :, None]
        mean = mx.sum(mx.where(mask, h, 0), axis=1) / mx.sum(mask, axis=1)
        chunks.append(np.array(mean))
        notify(i + len(seqs), len(prompts))
    result = np.vstack(chunks)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite hidden features')
    return result
