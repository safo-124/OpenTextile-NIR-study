"""Shared loading of the per-sample noise files written by step 8."""
import numpy as np

from otnir.cubes import UNVERIFIED, CubeStore
from otnir.data import DATA_DIR, clean_mask, load
from otnir.stripes import scale

CACHE = DATA_DIR / "cache" / "08_noise"
PATCHES = DATA_DIR / "cache" / "09_patches"


def labels():
    return [l for l in load().labels if l not in UNVERIFIED]


def common_columns():
    """Sensor columns covered by the textile region of every sample."""
    c = CubeStore().coords.loc[labels()]
    return int(c["x_start"].max()), int(c["x_end"].min())


def profiles():
    """(column profiles over the common columns, mean reflectance), one row per sample in `labels()` order."""
    x0, x1 = common_columns()
    z = [np.load(CACHE / f"{l}.npz") for l in labels()]
    return np.array([r["columns"][x0:x1] for r in z]), np.array([r["mean"] for r in z])


def setup():
    ds, names = load(), labels()
    clean = dict(zip(ds.labels, clean_mask(ds)))
    use = np.array([i for i, l in enumerate(names) if clean[l]])
    y = dict(zip(ds.labels, ds.target("natural")))
    P, M = profiles()
    return ds.wavelengths, names, use, np.array([y[names[i]] for i in use]), P, M


def noisy_patches(b, level, structure, repeat, S):
    """Patch reflectances (textiles x patches x bands) with added noise, their stripe strength and sensor columns."""
    wl, names, use, y, P, M = S
    z = [np.load(PATCHES / f"{names[i]}.npz") for i in use]
    R, E = np.array([r[f"R{b}"] for r in z]), np.array([r[f"E{b}"] for r in z])
    noise, cols = np.array([r["noise"] for r in z]), z[0][f"cols{b}"]
    n = len(R)
    rng = np.random.default_rng([7, repeat])  # same donors for both structures, so the comparison is paired
    donor = (np.arange(n) + rng.integers(1, n)) % n
    gain = np.sqrt(level ** 2 - 1)
    if structure == "recorded":
        added = gain * E[donor]
    else:
        added = gain * noise[donor][:, None, :] / b * rng.normal(size=R.shape)
    X = R + added
    strength = scale(M[use])
    if structure == "recorded":
        strength = strength + gain * scale(M[use][donor])
    return X, strength, cols
