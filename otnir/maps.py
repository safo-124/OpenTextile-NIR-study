"""Fibre maps: a prediction, an uncertainty and a "do not judge" flag for every block of an image.

The model never sees the textile it maps. Its spread comes from refitting on resampled textiles, and the interval is scaled
so that it covers the labels of held-out training textiles at the chosen rate (cross-validated conformal scaling).
"""
import numpy as np

from .bands import absorbance, inner_splits, pls_path, snv


def features(R):
    return snv(absorbance(R))


class FibreModel:
    def __init__(self, A, y, groups, comps, n_boot=100, seed=0):
        self.ids = np.unique(groups)
        rows = {g: np.flatnonzero(groups == g) for g in self.ids}
        self.coef = self._fit(A, y, comps)
        rng = np.random.default_rng(seed)
        self.boot = []
        for _ in range(n_boot):
            r = np.concatenate([rows[g] for g in rng.choice(self.ids, len(self.ids))])
            self.boot.append(self._fit(A[r], y[r], comps))
        # distance from the training spectra: Hotelling T2 inside a PCA model and the residual Q outside it
        self.mean = A.mean(axis=0)
        _, s, Vt = np.linalg.svd(A - self.mean, full_matrices=False)
        self.V, self.var = Vt[:comps].T, s[:comps] ** 2 / (len(A) - 1)

    @staticmethod
    def _fit(A, y, comps):
        B, xm, ym = pls_path(A, y, comps)
        return B[:, -1], ym - xm @ B[:, -1]

    def predict(self, A):
        return A @ self.coef[0] + self.coef[1]

    def spread(self, A):
        """Standard deviation of the prediction over models refitted on resampled textiles."""
        return np.std([A @ b + c for b, c in self.boot], axis=0, ddof=1)

    def distance(self, A):
        D = A - self.mean
        T = D @ self.V
        return (T ** 2 / self.var).sum(axis=-1), ((D - T @ self.V.T) ** 2).sum(axis=-1)


def choose_components(A, y, groups, max_comp=10):
    ids, m = np.unique(groups), min(max_comp, A.shape[1] - 1)
    err = np.zeros(m)
    for tr, te in inner_splits(len(ids)):
        a, b = np.isin(groups, ids[tr]), np.isin(groups, ids[te])
        B, xm, ym = pls_path(A[a], y[a], m)
        err += (((A[b] - xm) @ B + ym - y[b][:, None]) ** 2).sum(axis=0)
    return int(np.argmin(err)) + 1


def calibrate(A, y, groups, comps, level=0.9, limit=95, n_boot=30, folds=10, seed=0):
    """Hold out training textiles in turn. Returns the floor and scale of the interval, for blocks and for textile means,
    and the T2 and Q limits that held-out blocks stay under `limit` % of the time."""
    ids = np.random.default_rng(seed).permutation(np.unique(groups))
    err, sd, t2, q, who = [], [], [], [], []
    for part in np.array_split(ids, folds):
        te = np.isin(groups, part)
        m = FibreModel(A[~te], y[~te], groups[~te], comps, n_boot, seed)
        d = m.distance(A[te])
        err.append(m.predict(A[te]) - y[te]); sd.append(m.spread(A[te])); t2.append(d[0]); q.append(d[1]); who.append(groups[te])
    err, sd, who = map(np.concatenate, (err, sd, who))
    out = {"t2": np.percentile(np.concatenate(t2), limit), "q": np.percentile(np.concatenate(q), limit)}
    mean_err = np.array([err[who == g].mean() for g in np.unique(who)])
    mean_sd = np.array([sd[who == g].mean() for g in np.unique(who)])
    for name, e, s in (("block", err, sd), ("textile", mean_err, mean_sd)):
        floor = np.sqrt((e ** 2).mean())
        n = len(mean_err)  # textiles are the independent units, also for blocks
        out[name] = (floor, np.quantile(np.abs(e) / np.sqrt(floor ** 2 + s ** 2), min(1, level * (n + 1) / n)))
    return out


def half_width(sd, floor_scale):
    return floor_scale[1] * np.sqrt(floor_scale[0] ** 2 + sd ** 2)


def position_profiles(maps, starts, side, size=512):
    """Each map's mean deviation from its own average at every sensor column (textiles x columns, NaN where not covered)."""
    G = np.full((len(maps), size), np.nan)
    for g, z, x0 in zip(G, maps, starts):
        g[x0:x0 + side * z.shape[1]] = np.repeat((z - z.mean()).mean(axis=0), side)
    return G


def position_correction(profiles, start, n_blocks, side, leave_out=None, min_textiles=10):
    """Average drift across the sensor line for the block columns of one map, learned from the other textiles."""
    P = profiles if leave_out is None else np.delete(profiles, leave_out, axis=0)
    n = np.isfinite(P).sum(axis=0)
    ok = np.flatnonzero(n >= min_textiles)
    drift = np.interp(np.arange(P.shape[1]), ok, np.nansum(P[:, ok], axis=0) / n[ok])  # ends keep the nearest known value
    c = drift[start:start + side * n_blocks].reshape(n_blocks, side).mean(axis=1)
    return c - c.mean()  # the textile's average is left as it was
