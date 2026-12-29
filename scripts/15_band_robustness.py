"""Step 15: does the band-count result depend on where the band edges fall? (mean spectra, SNV, as in step 12)"""
import importlib

import numpy as np
from joblib import Parallel, delayed

from _common import save_json
from otnir.bands import RANGES

step12 = importlib.import_module("12_bands")
SHIFTS = (-30, -20, -10, 0, 10, 20, 30)  # nm; the upper end stops at the last recorded band


def rmse(X, wl, y, k, shift=0):
    lo, hi = RANGES["1411-2536"]
    use = (wl >= lo + shift) & (wl <= hi + shift)
    p, _ = step12.even(X[:, use], wl[use], y, "953-2548", k, "snv")  # the widest range keeps every band passed in
    return round(float(np.sqrt(((p - y) ** 2).mean())), 2)


def main():
    c = step12.data()
    args = c.X, c.wavelengths, c.target("natural")
    counts = list(range(5, 21))
    by_count = Parallel(n_jobs=3)(delayed(rmse)(*args, k) for k in counts)
    out = {"rmse_by_band_count": dict(zip(map(str, counts), by_count)), "shifts_nm": SHIFTS,
           "rmse_by_edge_shift": {str(k): Parallel(n_jobs=3)(delayed(rmse)(*args, k, s) for s in SHIFTS) for k in (8, 12, 15, 20, 25)}}
    save_json("15_band_robustness.json", out)
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    main()
