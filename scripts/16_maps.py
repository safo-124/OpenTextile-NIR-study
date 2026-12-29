"""Step 16: fibre maps with uncertainty for every textile that has a verified cube.

15 equal bands, 1411 to 2536 nm, one prediction per 4 x 4 pixel block. Clean textiles are mapped by a model trained on the
other clean textiles. Outliers and textiles of unknown composition are mapped by a model trained on all clean ones.
A drift across the sensor line, common to all textiles, is learned from the other clean textiles and removed.
"""
import numpy as np
import pandas as pd

from _common import RESULTS, save_json
from _noise_data import PATCHES, labels, setup
from otnir.bands import RANGES, group
from otnir.cubes import CubeStore
from otnir.data import DATA_DIR, load
from otnir.maps import FibreModel, calibrate, choose_components, features, half_width, position_correction, position_profiles
from otnir.noise import block_means

MAPS, SIDE, K, RANGE = DATA_DIR / "cache" / "16_maps", 4, 15, RANGES["1411-2536"]


def blocks(store, lab, wl):
    f = MAPS / f"{lab}_bands.npy"
    if not f.exists():
        roi, _ = store.roi(lab)
        a = block_means(roi, SIDE)
        np.save(f, group(a, wl, RANGE, K)[0].astype(np.float32))
    return np.load(f)


def main():
    names = labels()
    store = CubeStore()
    if not store.available() or not all((PATCHES / f"{l}.npz").exists() for l in names):
        print("Image cubes or patch files not found, skipping")
        return
    MAPS.mkdir(parents=True, exist_ok=True)
    wl, _, use, y, _, _ = setup()
    ds = load()
    label, flag = dict(zip(ds.labels, ds.target("natural"))), dict(zip(ds.labels, ds.meta["flag"]))
    R = np.array([np.load(PATCHES / f"{names[i]}.npz")[f"R{SIDE}"] for i in use])
    m = R.shape[1]
    A = features(group(R, wl, RANGE, K)[0]).reshape(-1, K)
    who, yy = np.repeat(use, m), np.repeat(y, m)

    def model(keep):
        h = choose_components(A[keep], yy[keep], who[keep])
        return FibreModel(A[keep], yy[keep], who[keep], h), calibrate(A[keep], yy[keep], who[keep], h), h

    everything, rows, raw = model(np.ones(len(A), bool)), [], {}
    for i, lab in enumerate(names):
        clean = i in use
        f, cal, h = model(who != i) if clean else everything
        Z = features(blocks(store, lab, wl).astype(float))
        pred, sd = f.predict(Z), f.spread(Z)
        t2, q = f.distance(Z)
        judge = (t2 <= cal["t2"]) & (q <= cal["q"])
        width = half_width(sd, cal["block"])
        raw[lab] = {"raw": pred, "width": width, "judge": judge}
        known = clean or "unknown" not in str(flag[lab]).lower()
        rows.append({"sample": lab, "group": "clean" if clean else ("outlier" if known else "unknown"),
                     "label": label[lab] if known else np.nan, "predicted": pred.mean(),
                     "half_width_90": float(half_width(sd.mean(), cal["textile"])), "model_spread": sd.mean(),
                     "share_flagged": 1 - judge.mean(),
                     "block_coverage": (np.abs(pred - label[lab]) <= width).mean() if known else np.nan, "components": h})
        print(f"{i + 1}/{len(names)} {lab}", flush=True)
    t = pd.DataFrame(rows)
    start = store.coords["x_start"].astype(int)
    clean = [names[i] for i in use]
    G = position_profiles([raw[l]["raw"] for l in clean], [start[l] for l in clean], SIDE)
    before, after = [], []
    for lab in names:
        z = raw[lab]["raw"]
        z = z - position_correction(G, start[lab], z.shape[1], SIDE, clean.index(lab) if lab in clean else None)
        np.savez_compressed(MAPS / f"{lab}_map.npz", pred=z, **raw[lab])
        before.append(raw[lab]["raw"].std()); after.append(z.std())
    t["spread_within_before"], t["spread_within"] = before, after
    along = position_profiles([raw[l]["raw"].T for l in clean], [int(store.coords.loc[l, "y_start"]) for l in clean], SIDE)
    np.savez(MAPS / "profiles.npz", across=G, along=along)
    t["error"] = t.predicted - t.label
    t["covered"] = np.where(t.label.isna(), np.nan, t.error.abs() <= t.half_width_90)
    t.to_csv(RESULTS / "16_maps.csv", index=False, float_format="%.4g")
    save_json("16_maps.json", summary(t))
    for k, v in summary(t).items():
        print(k, v)


def summary(t):
    out = {}
    for g, d in t.groupby("group"):
        out[g] = {"textiles": len(d), "median_half_width_90": d.half_width_90.median(), "median_spread_within_before": d.spread_within_before.median(), "median_spread_within": d.spread_within.median(),
                  "flagged_more_than_half": int((d.share_flagged > 0.5).sum())}
        if g != "unknown":
            kept = d[d.share_flagged <= 0.5]
            out[g] |= {"rmse_of_textile_mean": float(np.sqrt((d.error ** 2).mean())), "interval_covers_label": float(d.covered.mean()),
                       "block_interval_covers_label": d.block_coverage.mean(),
                       "covers_label_when_not_flagged": float(kept.covered.mean()), "not_flagged": len(kept)}
    k = t[t.group != "unknown"]
    out["rank_correlation_model_spread_vs_error"] = {"clean": float(t[t.group == "clean"][["model_spread", "error"]].abs().corr("spearman").iloc[0, 1]),
                                                     "clean_and_outliers": float(k[["model_spread", "error"]].abs().corr("spearman").iloc[0, 1])}
    return out


if __name__ == "__main__":
    main()
