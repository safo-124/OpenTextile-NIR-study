"""Step 19: why the VTT-trained model misses on NIST's textiles (exploratory: decided after seeing step 18).

a) two-faced fabrics: do three instruments agree that repeats fall into two groups?
b) humidity: does the reading of pure cotton follow the humidity of the measuring day, and does the water band?
c) complexity: which number of PLS components transfers, and could VTT's own data have told us?
d) the warning signal: does it separate well-read from badly read specimens?
e) loose fibres: how well does a model trained on NIST's own mixes do?
"""
import importlib

import numpy as np
import pandas as pd
from _common import RESULTS, save_json
from scipy.stats import linregress, spearmanr
from sklearn.model_selection import LeaveOneGroupOut

from otnir.evaluate import loo_predict, rmse
from otnir.nist import available, humidity, read_handheld
from otnir.preprocess import snv

step18 = importlib.import_module("18_nist_transfer")
SULPHUR = ("A01", "A02")
TWO_FACED = ("D04", "D06", "D11")


def index_scale(ids, X, table):
    """0 = NIST's pure polyester cloth, 100 = its pure cotton cloth, in the spectra of one instrument."""
    Z = snv(X.astype(float))
    pure = table[(table.group == "cloth") & table.source.isin(["A", "B"]) & ~table.index.str.startswith(SULPHUR)]
    cotton, pet = (Z[np.isin(ids, pure.index[pure[f] == 100])].mean(axis=0) for f in ("Cotton", "Polyester"))
    d = cotton - pet
    return 100 * (Z - pet) @ d / (d @ d)


def main():
    if not (available() and (RESULTS / "18_nist_predictions.csv").exists()):
        print("NIST files or step 18 results not found, skipping")
        return
    c, yv = step18.vtt()
    wl, _, Xn, ids, reps, Xr = step18.nist()
    t = pd.read_csv(RESULTS / "18_nist_predictions.csv", index_col=0)
    ok = ~np.isnan(Xn).any(axis=0)
    Av, An = (step18.PREP.apply(X[:, ok], wl[ok]) for X in (c.X, Xn))
    cloth, loose = (t.group == "cloth").to_numpy(), (t.group == "loose fibres").to_numpy()
    sulphur = t.index.str.startswith(SULPHUR)
    label, err = t.label.to_numpy(), (t.pred - t.label).to_numpy()
    out = {}

    def group_rmse(e):
        return {"cloth": rmse(e[cloth], 0), "cloth_without_sulphur_black": rmse(e[cloth & ~sulphur], 0), "loose": rmse(e[loose], 0)}

    blends = cloth & (label > 0) & (label < 100)
    out["errors"] = group_rmse(err) | {
        "pure_cotton_without_sulphur_black": {"n": int((cloth & (label == 100) & ~sulphur).sum()), "bias": float(err[cloth & (label == 100) & ~sulphur].mean())},
        "pure_polyester": {"n": int((cloth & (label == 0)).sum()), "bias": float(err[cloth & (label == 0)].mean())},
        "blends": {"n": int(blends.sum()), "bias": float(err[blends].mean()), "rmse": rmse(err[blends], 0)}}

    # a) two-faced fabrics
    use = (wl >= 1550) & (wl <= 1950)
    rows = []
    for name, (i, r, X) in {"benchtop": (ids, reps, Xr[:, use]), "handheld S": read_handheld("S"), "handheld F": read_handheld("F")}.items():
        v = index_scale(i, X, t)
        rows += [{"instrument": name, "sample": a, "repeat": int(b), "index": round(float(x), 1)} for a, b, x in zip(i, r, v)]
    face = pd.DataFrame(rows)
    face.to_csv(RESULTS / "19_nist_repeats.csv", index=False)
    out["two_faced"] = {s: {n: sorted(g["index"].tolist()) for n, g in face[face["sample"].str.startswith(s)].groupby("instrument")} for s in TWO_FACED}

    # b) humidity, pure cotton cloth; the day is the unit because specimens of one day share the humidity
    h = humidity()
    A = np.log10(1 / Xn[:, ok])
    at = lambda nm: A[:, np.abs(wl[ok] - nm).argmin()]
    q = pd.DataFrame({"rh": [h.rh.get(i[:3], np.nan) for i in t.index], "day": [h.day.get(i[:3]) for i in t.index], "error": err,
                      "water": (at(1935) - at(1850)) / A[:, step18.PREP.mask(wl[ok])].std(axis=1)}, index=t.index)
    q = q[cloth & (label == 100) & ~sulphur]
    d = q.groupby("day")[["rh", "error", "water"]].mean()
    line = linregress(d.rh, d.error)
    q.round(3).to_csv(RESULTS / "19_nist_humidity.csv")
    out["humidity"] = {"specimens": len(q), "days": len(d), "rank_corr_error": float(spearmanr(d.rh, d.error)[0]),
                       "rank_corr_water_band": float(spearmanr(d.rh, d.water)[0]),
                       "points_per_10_percent_rh": 10 * float(line.slope), "standard_error": 10 * float(line.stderr)}

    # c) complexity
    out["components"] = [{"components": k, "vtt_leave_one_out": rmse(yv, loo_predict(Av, yv, "pls", k))}
                         | group_rmse(step18.predict(step18.fit(Av, yv, k), An) - label) for k in range(1, 9)]

    # d) warning signal
    score = np.maximum(t.t2, t.q).to_numpy()
    out["warning"] = {f"{g}, {'flagged' if f else 'passed'}": {"n": int(s.sum()), "rmse": rmse(err[s], 0)}
                      for g in ("cloth", "loose fibres") for f in (True, False) for s in [(t.group == g).to_numpy() & (t.flagged == f).to_numpy()]}
    out["warning"]["score_as_multiple_of_limit"] = {
        "cloth without sulphur black, highest": float(score[cloth & ~sulphur].max()), "sulphur black, lowest": float(score[sulphur].min()),
        "unlearned fibres, lowest": float(score[(t.group == "unlearned fibres").to_numpy()].min())}

    # e) loose fibres with a model of their own, one mix left out at a time
    own = np.empty(loose.sum())
    for tr, te in LeaveOneGroupOut().split(own, groups=t.fabric[loose]):
        own[te] = step18.predict(step18.fit(An[loose][tr], label[loose][tr]), An[loose][te])
    out["loose_own_model_rmse"] = rmse(label[loose], own)
    out["loose_batch_sd"] = float(t[loose & (label > 0) & (label < 100)].groupby("fabric").pred.std().median())
    out["repair_without_sulphur_black"] = step18.repair(Av, yv, An[cloth & ~sulphur], label[cloth & ~sulphur], t.pred.to_numpy()[cloth & ~sulphur])

    save_json("19_nist_reasons.json", out)
    for k, v in out.items():
        print(k, pd.DataFrame(v).round(2).to_string() if isinstance(v, list) else v)


if __name__ == "__main__":
    main()
