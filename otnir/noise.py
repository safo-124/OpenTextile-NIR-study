"""Estimating the noise that is already in the images.

A textile is not a uniform target, so the spread between pixels mixes weave and shading with sensor noise. Two
estimates bracket the noise:

* `regression_noise`: predict each band from the other bands across all pixels and keep the residual (the noise step of
  HySime, Bioucas-Dias and Nascimento 2008). Real reflectance is highly redundant between bands and independent noise is
  not. Noise shared by neighbouring bands is partly predicted away, so `gap` leaves out the nearest bands as a check.
  A band much cleaner than the rest reads high, because its signal is predicted from noisier bands.
* `neighbour_noise`: the difference between adjacent pixels on a line. This keeps fine texture, so it is an upper bound.
"""
import numpy as np


def _chunks(n, size=8192):
    return (slice(i, min(i + size, n)) for i in range(0, n, size))


def regression_noise(cube: np.ndarray, gap: int = 0):
    """Return (noise standard deviation per band, residual cube). `gap`: bands left out on each side.

    Works through the pixels in chunks so a full region needs about 100 MB beyond the cube itself.
    """
    ny, nx, nb = cube.shape
    X = cube.reshape(-1, nb)
    mean = X.mean(axis=0, dtype=float)
    C = np.zeros((nb, nb))
    for s in _chunks(len(X)):
        D = X[s] - mean
        C += D.T @ D
    ridge = 1e-10 * np.trace(C) / nb
    W = np.zeros((nb, nb))
    for k in range(nb):
        use = np.abs(np.arange(nb) - k) > gap
        W[use, k] = np.linalg.solve(C[np.ix_(use, use)] + ridge * np.eye(use.sum()), C[use, k])
    E = np.empty(X.shape, dtype=np.float32)
    ss = np.zeros(nb)
    for s in _chunks(len(X)):
        D = X[s] - mean
        R = D - D @ W
        E[s] = R
        ss += (R ** 2).sum(axis=0)
    return np.sqrt(ss / (len(X) - nb)), E.reshape(ny, nx, nb)


def neighbour_noise(cube: np.ndarray) -> np.ndarray:
    """Pixel-to-pixel spread along the line, one line at a time."""
    ss, total, n = 0.0, 0.0, 0
    for line in cube:
        d = np.diff(line.astype(float), axis=0)
        ss, total, n = ss + (d ** 2).sum(axis=0), total + d.sum(axis=0), n + len(d)
    return np.sqrt((ss / n - (total / n) ** 2) / 2)


def block_means(cube: np.ndarray, b: int) -> np.ndarray:
    """Average b x b pixel blocks, dropping the incomplete edge."""
    ny, nx, nb = cube.shape
    c = cube[: ny // b * b, : nx // b * b]
    return c.reshape(ny // b, b, nx // b, b, nb).mean(axis=(1, 3))


def averaging_curve(residual: np.ndarray, blocks=(1, 2, 4, 8, 16, 32)) -> np.ndarray:
    """Noise left after averaging b x b pixels, relative to one pixel (median over bands). Independent noise gives 1/b."""
    s = np.array([block_means(residual, b).std(axis=(0, 1)) for b in blocks])
    return np.median(s / s[0], axis=1)
