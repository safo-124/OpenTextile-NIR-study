"""Step 12: how many wavelength bands does the prediction need, and from which range?

56 clean textiles with a verified cube, mean spectra, leave-one-textile-out. Two ways of using few bands:
  even    the range is split into k equal, touching channels (a simpler spectrometer); PLS after SNV, or after
          removing brightness only (centre)
  chosen  k channels of about 22 nm picked by forward selection inside each training fold (a filter or LED camera)
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from _common import RESULTS, save_json
from otnir.bands import NORMALISE, RANGES, absorbance, fit_differences, fit_pls, forward_select, group
from otnir.cubes import UNVERIFIED
from otnir.data import DATA_DIR, clean_mask, load

EVEN, CHOSEN, WIDTH = (None, 100, 50, 25, 15, 10, 8, 6, 5, 4, 3), (2, 3, 4, 5, 6, 8, 10, 12), 4


def data():
    ds = load()
    return ds.subset(clean_mask(ds) & ~np.isin(ds.labels, UNVERIFIED))


def even(X, wl, y, name, k, norm):
    A = NORMALISE[norm](absorbance(group(X, wl, RANGES[name], k)[0]))
    pred, comps = np.empty(len(y)), []
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        f, h = fit_pls(A[tr], y[tr])
        pred[i] = f(A[[i]])[0]
        comps.append(h)
    return pred, comps


def candidates(X, wl, name):
    n = ((wl >= RANGES[name][0]) & (wl <= RANGES[name][1])).sum() // WIDTH
    R, centres = group(X, wl, RANGES[name], n)
    return absorbance(R), centres


def chosen(X, wl, y, name, i):
    A, _ = candidates(X, wl, name)
    tr = np.arange(len(y)) != i
    order = forward_select(A[tr], y[tr], max(CHOSEN))
    return order, [fit_differences(A[tr], y[tr], order[:k])(A[[i]])[0] for k in CHOSEN]


def main():
    c = data()
    X, wl, y = c.X, c.wavelengths, c.target("natural")
    n = len(y)
    jobs = [(name, k, norm) for norm in NORMALISE for name in RANGES for k in EVEN]
    res = Parallel(n_jobs=3)(delayed(even)(X, wl, y, *j) for j in jobs)
    preds = {(name, "even, " + norm, k): p for (name, k, norm), (p, _) in zip(jobs, res)}
    comps = {(name, "even, " + norm, k): float(np.median(h)) for (name, k, norm), (_, h) in zip(jobs, res)}
    orders = {}
    for name in RANGES:
        r = Parallel(n_jobs=3)(delayed(chosen)(X, wl, y, name, i) for i in range(n))
        orders[name] = np.array([o for o, _ in r])
        for j, k in enumerate(CHOSEN):
            preds[(name, "chosen", k)] = np.array([p[j] for _, p in r])

    ref = (preds[("1411-2536", "even, snv", None)] - y) ** 2
    pick = np.random.default_rng(0).integers(0, n, (4000, n))
    rows = []
    for (name, how, k), p in preds.items():
        e = (p - y) ** 2
        d = np.sqrt(e[pick].mean(axis=1)) - np.sqrt(ref[pick].mean(axis=1))
        width = np.diff(group(X, wl, RANGES[name], k)[1]).mean() if how != "chosen" else WIDTH * 5.55
        rows.append({"range_nm": name, "bands": how, "k": k or int(((wl >= RANGES[name][0]) & (wl <= RANGES[name][1])).sum()),
                     "width_nm": width, "components": comps.get((name, how, k), np.nan), "rmse": np.sqrt(e.mean()),
                     "r2": 1 - e.sum() / ((y - y.mean()) ** 2).sum(), "max_error": np.sqrt(e.max()),
                     "vs_all_bands": np.sqrt(e.mean()) - np.sqrt(ref.mean()), "low": np.percentile(d, 2.5), "high": np.percentile(d, 97.5)})
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "12_bands.csv", index=False, float_format="%.4g")
    print(t.round(2).to_string())

    out = {"textiles": n, "reference": "1411-2536 nm, every band", "selection": {}}
    for name in RANGES:
        centres = candidates(X, wl, name)[1]
        full = forward_select(candidates(X, wl, name)[0], y, max(CHOSEN))
        out["selection"][name] = {
            "order_all_textiles_nm": centres[full].round().tolist(),
            "share_of_folds_first6": {f"{centres[b]:.0f}": float((orders[name][:, :6] == b).any(axis=1).mean())
                                      for b in np.argsort(-np.array([(orders[name][:, :6] == q).any(axis=1).mean() for q in range(len(centres))]))[:10]}}
        print(name, out["selection"][name])
    save_json("12_bands.json", out)
    (DATA_DIR / "cache").mkdir(exist_ok=True)
    np.savez(DATA_DIR / "cache" / "12_orders.npz", **orders)


if __name__ == "__main__":
    main()
