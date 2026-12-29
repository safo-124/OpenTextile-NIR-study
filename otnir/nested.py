"""Nested cross-validation: the outer loop scores, the inner loop chooses.

Outer loop: leave-one-out, to stay comparable with the data article.
Inner loop: 5-fold cross-validation on the training samples only, used to choose the number of
PLS components (and, optionally, the preprocessing). The held-out sample never influences a choice.
"""
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import LeaveOneOut

from .evaluate import cv_predict, inner_cv, make_model, rmse


def _choose(As, y, kind, hypers, seed):
    """Return (prep index, hyper) with the lowest inner-CV RMSE."""
    best = (np.inf, None, None)
    for i, A in enumerate(As):
        for h in hypers:
            e = rmse(y, cv_predict(A, y, kind, h, inner_cv(seed)))
            if e < best[0]:
                best = (e, i, h)
    return best[1], best[2]


def _one(train, test, As, y, kind, hypers, seed):
    i, h = _choose([A[train] for A in As], y[train], kind, hypers, seed)
    m = make_model(kind, h).fit(As[i][train], y[train])
    return int(test[0]), float(np.ravel(m.predict(As[i][test]))[0]), i, h


def nested_loo(As, y, kind="pls", hypers=None, seed=0, n_jobs=2):
    """As: list of preprocessed matrices (one per candidate preprocessing, row-wise so no leakage)."""
    out = Parallel(n_jobs=n_jobs)(
        delayed(_one)(tr, te, As, y, kind, hypers, seed) for tr, te in LeaveOneOut().split(As[0]))
    out.sort()
    pred = np.array([o[1] for o in out])
    chosen = [(o[2], o[3]) for o in out]
    return pred, chosen
