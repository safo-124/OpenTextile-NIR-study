"""The camera's fixed column pattern: learning it from other samples and removing it.

Each sensor column carries a small error that repeats from one image to the next. `profiles` holds each sample's column
means of the noise residual (samples x columns x bands), and `means` its mean reflectance (samples x bands). The pattern
strength grows roughly with the square root of the reflectance, which also keeps very dark fabrics from being
over-corrected.
"""
import numpy as np

POWER = 0.5


def scale(mean_reflectance):
    return np.clip(mean_reflectance, 0, None) ** POWER


def learn(profiles: np.ndarray, means: np.ndarray, leave_out=None) -> np.ndarray:
    """Unit pattern (columns x bands) averaged over samples, without the samples listed in `leave_out`."""
    keep = np.ones(len(profiles), bool)
    if leave_out is not None:
        keep[leave_out] = False
    centred = profiles[keep] - profiles[keep].mean(axis=1, keepdims=True)
    return (centred / scale(means[keep])[:, None, :]).mean(axis=0)


def variance_left(profiles, means) -> np.ndarray:
    """Share of each sample's column variance left after removing a pattern learned from the other samples."""
    out = []
    for i, p in enumerate(profiles):
        c = p - p.mean(axis=0)
        out.append(np.median(((c - learn(profiles, means, i) * scale(means[i])) ** 2).mean(axis=0) / (c ** 2).mean(axis=0)))
    return np.array(out)
