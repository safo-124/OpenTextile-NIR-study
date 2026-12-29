"""Step 13: do few bands still work when the camera is also noisier?

Same patches and recorded noise as step 10 (no stripe removal), with the band layouts of step 12. Chosen channels come from
the training textiles of each fold (saved by step 12).
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from _common import RESULTS
from _noise_data import PATCHES, labels, noisy_patches, setup
from otnir.bands import RANGES, absorbance, fit_differences, fit_pls, group, snv
from otnir.data import DATA_DIR

ORDERS = DATA_DIR / "cache" / "12_orders.npz"
LAYOUTS = [("1411-2536", "even", None), ("1411-2536", "even", 25), ("1411-2536", "even", 15), ("1411-2536", "even", 8),
           ("953-1700", "chosen", 8), ("953-1700", "chosen", 12)]


def run(layout, b, level, repeat, S):
    (name, how, k), wl, y = layout, S[0], S[3]
    X, _, _ = noisy_patches(b, level, "recorded", repeat, S)
    n, m, _ = X.shape
    use = (wl >= RANGES[name][0]) & (wl <= RANGES[name][1])
    A = absorbance(group(X, wl, RANGES[name], k if how == "even" else use.sum() // 4)[0])
    A = snv(A) if how == "even" else A
    who, yy = np.repeat(np.arange(n), m), np.repeat(y, m)
    pred = np.empty((n, m))
    for i in range(n):
        tr, flat = who != i, A.reshape(n * m, -1)
        if how == "even":
            f = fit_pls(flat[tr], yy[tr], who[tr])[0]
        else:
            f = fit_differences(flat[tr], yy[tr], list(np.load(ORDERS)[name][i][:k]))
        pred[i] = f(A[i])
    return ((pred - y[:, None]) ** 2).mean(axis=1)


def main():
    if not ORDERS.exists() or not all((PATCHES / f"{l}.npz").exists() for l in labels()):
        print("Patch files or step 12 results not found, skipping")
        return
    S = setup()
    jobs = [(q, b, level, r) for q in LAYOUTS for b in (1, 16) for level in (1, 8) for r in range(1 if level == 1 else 3)]
    res = Parallel(n_jobs=3)(delayed(run)(*j, S) for j in jobs)
    mse = lambda q, b, l: np.mean([v for j, v in zip(jobs, res) if j[:3] == (q, b, l)], axis=0)
    pick = np.random.default_rng(0).integers(0, len(S[3]), (4000, len(S[3])))
    rows = []
    for q in LAYOUTS:
        for b in (1, 16):
            for level in (1, 8):
                e, ref = mse(q, b, level), mse(LAYOUTS[0], b, level)
                d = np.sqrt(e[pick].mean(axis=1)) - np.sqrt(ref[pick].mean(axis=1))
                rows.append({"range_nm": q[0], "bands": q[1], "k": q[2] or 203, "pixels": b * b, "noise_level": level,
                             "rmse": np.sqrt(e.mean()), "vs_all_bands": np.sqrt(e.mean()) - np.sqrt(ref.mean()),
                             "low": np.percentile(d, 2.5), "high": np.percentile(d, 97.5)})
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "13_bands_and_noise.csv", index=False, float_format="%.4g")
    print(t.round(2).to_string())


if __name__ == "__main__":
    main()
