"""Fewer and wider wavelength bands: grouping, choosing, and scoring without leakage.

Bands are combined in reflectance, as a wider filter would do, and turned into absorbance afterwards. Everything that is
chosen (number of PLS components, which bands to keep) is chosen on training textiles only.
"""
import numpy as np
from sklearn.model_selection import KFold

RANGES = {"953-1700": (950.0, 1700.0),    # standard InGaAs detector
          "1411-2536": (1411.0, 2536.0),  # the data article's range
          "953-2548": (950.0, 2550.0)}    # everything recorded


def group(X, wl, rng, k=None):
    """Average neighbouring bands into k equal-width channels (None: keep every band). Returns (channels, centres)."""
    use = np.flatnonzero((wl >= rng[0]) & (wl <= rng[1]))
    parts = [[i] for i in use] if k is None else np.array_split(use, k)
    return np.stack([X[..., p].mean(axis=-1) for p in parts], axis=-1), np.array([wl[p].mean() for p in parts])


def absorbance(R, floor=1e-3):
    return np.log10(1.0 / np.clip(R, floor, None))


def snv(A):
    return (A - A.mean(axis=-1, keepdims=True)) / A.std(axis=-1, keepdims=True)


def centre(A):
    """Remove brightness only (the mean absorbance), keeping the depth of the absorption bands."""
    return A - A.mean(axis=-1, keepdims=True)


NORMALISE = {"snv": snv, "centre": centre}


def pls_path(X, y, max_comp):
    """PLS1 coefficients for 1..max_comp components (columns), with the centring terms."""
    xm, ym = X.mean(axis=0), y.mean()
    X, r = X - xm, y - ym
    W, P, Q, B = [], [], [], []
    for _ in range(max_comp):
        w = X.T @ r
        nw = np.linalg.norm(w)
        if nw < 1e-12:
            B.append(B[-1])
            continue
        w /= nw
        t = X @ w
        tt = t @ t
        p, q = X.T @ t / tt, r @ t / tt
        X, r = X - np.outer(t, p), r - q * t
        W.append(w); P.append(p); Q.append(q)
        Wm, Pm = np.array(W).T, np.array(P).T
        B.append(Wm @ np.linalg.solve(Pm.T @ Wm, np.array(Q)))
    return np.array(B).T, xm, ym


def inner_splits(n, seeds=(0, 1, 2)):
    return [s for seed in seeds for s in KFold(5, shuffle=True, random_state=seed).split(np.arange(n))]


def fit_pls(A, y, groups=None, max_comp=10):
    """PLS with the number of components chosen by cross-validation over whole textiles. Returns a predict function."""
    groups = np.arange(len(y)) if groups is None else groups
    ids = np.unique(groups)
    m = min(max_comp, A.shape[1] - 1)
    err = np.zeros(m)
    for tr, te in inner_splits(len(ids)):
        a, b = np.isin(groups, ids[tr]), np.isin(groups, ids[te])
        B, xm, ym = pls_path(A[a], y[a], m)
        err += (((A[b] - xm) @ B + ym - y[b][:, None]) ** 2).sum(axis=0)
    h = int(np.argmin(err))
    B, xm, ym = pls_path(A, y, h + 1)
    return (lambda Z: (Z - xm) @ B[:, h] + ym), h + 1


def _solve(F, y):
    G = np.concatenate([np.ones(F.shape[:-1] + (1,)), F], axis=-1)
    C = np.swapaxes(G, -1, -2) @ G
    C = C + 1e-9 * np.trace(C, axis1=-2, axis2=-1)[..., None, None] * np.eye(C.shape[-1])
    return np.linalg.solve(C, (np.swapaxes(G, -1, -2) @ y)[..., None])[..., 0]


def _predict(F, beta):
    return beta[..., :1] + (F @ beta[..., 1:, None])[..., 0]


def differences(A, chosen):
    """Absorbance of each chosen channel relative to the first: brightness cancels out."""
    return A[:, chosen[1:]] - A[:, [chosen[0]]]


def fit_differences(A, y, chosen):
    beta = _solve(differences(A, chosen), y)
    return lambda Z: _predict(differences(Z, chosen), beta)


def forward_select(A, y, k):
    """Add channels one at a time, each time the one with the lowest inner cross-validation error. Returns the order."""
    splits, nc = inner_splits(len(y)), A.shape[1]

    def score(F):  # F: candidates x textiles x features
        e = np.zeros(len(F))
        for tr, te in splits:
            e += ((_predict(F[:, te], _solve(F[:, tr], y[tr])) - y[te]) ** 2).sum(axis=1)
        return e

    i, j = np.triu_indices(nc, 1)
    best = int(np.argmin(score((A[:, j] - A[:, i]).T[..., None])))
    chosen = [int(i[best]), int(j[best])]
    while len(chosen) < k:
        rest = [c for c in range(nc) if c not in chosen]
        base = np.broadcast_to(differences(A, chosen), (len(rest),) + (len(y), len(chosen) - 1))
        F = np.concatenate([base, (A[:, rest] - A[:, [chosen[0]]]).T[..., None]], axis=-1)
        chosen.append(rest[int(np.argmin(score(F)))])
    return chosen
