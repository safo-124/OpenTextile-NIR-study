"""Cross-validation helpers."""
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, LeaveOneOut


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))


def r2(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2))


def make_model(kind: str, h):
    if kind == "pls":
        return PLSRegression(n_components=h, scale=False)
    if kind == "ridge":
        return Ridge(alpha=h)
    raise ValueError(kind)


def cv_predict(A, y, kind, h, cv, clip=False):
    p = np.empty(len(y))
    for tr, te in cv.split(A):
        m = make_model(kind, h).fit(A[tr], y[tr])
        p[te] = np.ravel(m.predict(A[te]))
    return np.clip(p, 0, 100) if clip else p


def loo_predict(A, y, kind, h, clip=False):
    return cv_predict(A, y, kind, h, LeaveOneOut(), clip)


def inner_cv(seed=0, k=5):
    return KFold(n_splits=k, shuffle=True, random_state=seed)
