"""Bound the influence of a separate classifier for each of two visible choice sizes."""

import numpy as np

from screening.prepare import need

from .lexical import WIDTH, predict

SIZES = (2, 3)
CAP = 0.35
SCALE = 0.4


def decide(logits, auxiliary):
    x = np.asarray(auxiliary, dtype=np.float64)
    dual = np.asarray(logits, dtype=np.float64)
    need(
        x.ndim == 1
        and len(x) in SIZES
        and dual.shape == (2, len(x))
        and np.isfinite(dual).all()
        and np.isfinite(x).all(),
        'Invalid specialist scores',
    )
    base = dual.mean(axis=0)
    adjustment = np.clip(SCALE * (x - x.mean()), -CAP, CAP)
    return dict(
        control=int(base.argmax()), specialist=int(x.argmax()), combined=int((base + adjustment).argmax())
    )


def load(path):
    w = np.load(path, allow_pickle=False)
    need(w.shape == (WIDTH,) and w.dtype == np.float64 and np.isfinite(w).all(), 'Bad specialist')
    return w


def apply(models, parsed, dual):
    n = len(parsed.texts)
    need(n in SIZES and n in models, 'Missing specialist')
    x = predict(models[n], parsed)
    return dict(logits=x.tolist(), choices=decide(dual, x))
