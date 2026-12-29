"""Preprocessing factorial used for the designed experiment and for nested selection."""
import itertools

from .preprocess import Prep

FACTORS = {
    "absorbance": [False, True],
    "deriv": [0, 1, 2],                                  # Savitzky-Golay, window 9, order 2
    "band": [(953.0, 2548.0), (1411.0, 2536.0)],         # full range vs the article's range
    "snv": [False, True],
}


def factorial():
    """All 24 combinations, as (levels dict, Prep)."""
    out = []
    for a, d, b, s in itertools.product(*FACTORS.values()):
        levels = {"absorbance": a, "deriv": d, "band": "1411-2536" if b[0] > 1000 else "full", "snv": s}
        out.append((levels, Prep(absorbance=a, window=9, deriv=d, band=b, snv=s)))
    return out


PLS_COMPONENTS = list(range(1, 11))
RIDGE_ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
