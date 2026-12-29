"""Step 18: does the VTT-trained model work on another laboratory's textiles? (plan: results/18_nist_test_plan.md)

A  the frozen model on NIST's NIR-SORT benchtop spectra, by group
B  whether T2 and Q warn about spectra the model should not be trusted on
C  repair with a few NIST cloth fabrics
"""
import numpy as np
import pandas as pd
from _common import RESULTS, save_json
from sklearn.cross_decomposition import PLSRegression

from otnir.data import clean_mask, load
from otnir.evaluate import loo_predict, rmse
from otnir.nist import available, load_repeats, samples
from otnir.preprocess import Prep

LV, PREP = 4, Prep(band=(1411.0, 2460.0))
NESTED_VTT = 5.45  # step 2, the yardstick fixed in the plan
KS, DRAWS, BOOT = (2, 4, 8, 16), 200, 5000


def vtt():
    ds = load()
    c = ds.subset(clean_mask(ds) & (ds.labels != "sample_45-2-1"))
    return c, c.target("natural")


def nist():
    """Mean spectrum per specimen on VTT's bands, the table, and the single repeats."""
    wl = load().wavelengths
    ids, reps, X = load_repeats(wl)
    t = samples()
    mean = np.array([X[ids == i].mean(axis=0) for i in t.index])
    return wl, t, mean, ids, reps, X


def fit(A, y, lv=LV):
    return PLSRegression(min(lv, len(y) - 1), scale=False).fit(A, y)


def predict(m, A):
    return np.ravel(m.predict(A))


def t2_q(m, A):
    T = m.transform(A)
    resid = (A - m._x_mean) - T @ m.x_loadings_.T
    return np.sum(T ** 2 / m.x_scores_.var(axis=0, ddof=1), axis=1), np.sum(resid ** 2, axis=1)


def limits(A, y, pct=95):
    ref = np.array([[v[0] for v in t2_q(fit(np.delete(A, i, 0), np.delete(y, i)), A[[i]])] for i in range(len(y))])
    return np.percentile(ref, pct, axis=0)


def summary(y, p, fabric, seed=0):
    """RMSE, bias and slope with a bootstrap over fabrics."""
    rng, names = np.random.default_rng(seed), np.unique(fabric)
    rows = [np.flatnonzero(fabric == n) for n in names]

    def stats(i):
        e = p[i] - y[i]
        slope = np.polyfit(y[i], p[i], 1)[0] if np.ptp(y[i]) > 0 else np.nan
        return np.sqrt((e ** 2).mean()), e.mean(), slope

    b = np.array([stats(np.concatenate([rows[j] for j in rng.integers(len(rows), size=len(rows))])) for _ in range(BOOT)])
    lo, hi = np.nanpercentile(b, [2.5, 97.5], axis=0)
    return {k: {"value": round(float(v), 2), "low": round(float(a), 2), "high": round(float(c), 2)}
            for k, v, a, c in zip(("rmse", "bias", "slope"), stats(np.arange(len(y))), lo, hi)}


def repair(Av, yv, An, yn, frozen):
    """Error on the unused cloth fabrics after spending k of them as reference samples."""
    out = []
    for k in KS:
        rng = np.random.default_rng(k)
        r = {"none": [], "line": [], "add": [], "nist_only": []}
        for _ in range(DRAWS):
            while True:  # a line needs at least two different cotton contents
                use = rng.choice(len(yn), k, replace=False)
                if np.ptp(yn[use]) >= 30:
                    break
            rest = np.setdiff1d(np.arange(len(yn)), use)
            r["none"].append(rmse(yn[rest], frozen[rest]))
            a, b = np.polyfit(frozen[use], yn[use], 1)
            r["line"].append(rmse(yn[rest], a * frozen[rest] + b))
            r["add"].append(rmse(yn[rest], predict(fit(np.vstack([Av, An[use]]), np.r_[yv, yn[use]]), An[rest])))
            r["nist_only"].append(rmse(yn[rest], predict(fit(An[use], yn[use], min(LV, max(1, k // 2))), An[rest])))
        out.append({"k": k} | {m: [round(float(q), 2) for q in np.percentile(v, [50, 10, 90])] for m, v in r.items()})
    return out


def main():
    if not available():
        print("NIST files not found, skipping (see data/README.md)")
        return
    c, yv = vtt()
    wl, t, Xn, ids, reps, Xr = nist()
    ok = ~np.isnan(Xn).any(axis=0)  # bands the NIST instrument covers completely
    Av, An, Ar = (PREP.apply(X[:, ok], wl[ok]) for X in (c.X, Xn, Xr))
    yn = (t["Cotton"] + t["Natural Polyamides"]).to_numpy()  # as VTT counts it: cotton + wool + lyocell
    m = fit(Av, yv)
    p = predict(m, An)
    own = {"loo_same_range": rmse(yv, loo_predict(Av, yv, "pls", LV)), "nested_article_range": NESTED_VTT}
    print(f"VTT, leave-one-out, {PREP.name()}: {own['loo_same_range']:.2f}")

    t2, q = t2_q(m, An)
    lim = limits(Av, yv)
    flag = (t2 > lim[0]) | (q > lim[1])
    t = t.assign(label=yn, cellulose=yn - t["Natural Polyamides"] + t["Regenerated Cellulosics"], pred=p.round(2),
                 t2=(t2 / lim[0]).round(3), q=(q / lim[1]).round(3), flagged=flag)
    groups = {}
    for g, s in t.groupby("group"):
        r = summary(s["label"].to_numpy(), s["pred"].to_numpy(), s["fabric"].to_numpy())
        r |= {"specimens": len(s), "fabrics": int(s["fabric"].nunique()), "flagged": int(s["flagged"].sum()),
              "flagged_t2": int((s["t2"] > 1).sum()), "flagged_q": int((s["q"] > 1).sum()),
              "rmse_guessing_vtt_mean": round(rmse(s["label"], np.full(len(s), yv.mean())), 2),
              "rmse_if_viscose_counts": round(rmse(s["cellulose"] + s["Natural Polyamides"], s["pred"]), 2)}
        groups[g] = r
        print(f"{g:20s} n={len(s):3d} " + "  ".join(f"{k} {r[k]['value']:6.2f} [{r[k]['low']:.2f}, {r[k]['high']:.2f}]"
              for k in ("rmse", "bias", "slope")) + f"  flagged {r['flagged']}  guess {r['rmse_guessing_vtt_mean']}")

    cloth = (t["group"] == "cloth").to_numpy()
    fixed = repair(Av, yv, An[cloth], yn[cloth], p[cloth])
    print(pd.DataFrame(fixed).to_string(index=False))

    pr = predict(m, Ar)
    within = pd.DataFrame({"id": ids, "p": pr}).groupby("id")["p"].std().dropna()
    t["repeat_sd"] = within.round(2)
    print(f"spread between repeats of one specimen: median {within.median():.2f} points")

    t.to_csv(RESULTS / "18_nist_predictions.csv")
    save_json("18_nist_transfer.json", {"own_data": own, "limits_t2_q": lim.tolist(), "groups": groups, "repair": fixed,
                                        "repeat_sd_median": float(within.median())})


if __name__ == "__main__":
    main()
