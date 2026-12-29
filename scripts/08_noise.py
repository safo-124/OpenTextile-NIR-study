"""Step 8: how much noise is in the images, and how fast does averaging pixels remove it?

Needs the image cubes (data/SWIR-HSI.zip or data/SWIR-HSI/). One sample is held in memory at a time and each finished
sample is cached, so the run can be stopped and restarted.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from _common import RESULTS, ROOT, save_json
from otnir.cubes import UNVERIFIED, CubeStore
from otnir.data import DATA_DIR, clean_mask, load
from otnir.noise import averaging_curve, neighbour_noise, regression_noise

BLOCKS = (1, 2, 4, 8, 16, 32)
GAP = 2  # neighbouring bands share noise, so leave two out on each side


def measure(store, label):
    roi, _ = store.roi(label)
    noise, E = regression_noise(roi, GAP)
    ny = E.shape[0]
    columns = np.full((512, E.shape[2]), np.nan)  # indexed by position on the sensor line, not within the region
    x0 = int(store.coords.loc[label, "x_start"])
    columns[x0:x0 + E.shape[1]] = E.mean(axis=0)
    half = ny // 2
    return {"mean": roi.mean(axis=(0, 1), dtype=float), "noise": noise, "neighbour": neighbour_noise(roi),
            "curve": averaging_curve(E, BLOCKS), "columns": columns,
            "band_corr": np.array([np.corrcoef(E[..., k].ravel(), E[..., k + 1].ravel())[0, 1]
                                   for k in range(E.shape[2] - 1)]),
            "column_excess": np.median(E.mean(axis=0).std(axis=0) / (E.std(axis=(0, 1)) / np.sqrt(ny))),
            "half_corr": profile_corr(E[:half].mean(axis=0), E[half:].mean(axis=0))}


def profile_corr(a, b):
    """Median over bands of the correlation between two column profiles, over the columns both cover."""
    ok = np.isfinite(a[:, 0]) & np.isfinite(b[:, 0])
    a, b = a[ok] - a[ok].mean(axis=0), b[ok] - b[ok].mean(axis=0)
    return float(np.median((a * b).sum(axis=0) / np.sqrt((a ** 2).sum(axis=0) * (b ** 2).sum(axis=0))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cubes", type=Path, default=DATA_DIR)
    ap.add_argument("--cache", type=Path, default=DATA_DIR / "cache" / "08_noise")
    ap.add_argument("--labels", nargs="*")
    a = ap.parse_args()
    store = CubeStore(a.cubes)
    if not store.available():
        print("Image cubes not found, skipping (see data/README.md)")
        return
    ds = load()
    labels = a.labels or [l for l in ds.labels if l not in UNVERIFIED]
    a.cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, lab in enumerate(labels, 1):
        f = a.cache / f"{lab}.npz"
        if not f.exists():
            tmp = f.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **measure(store, lab))
            tmp.replace(f)
        rows.append({k: v for k, v in np.load(f).items()})
        print(f"{i}/{len(labels)} {lab}", flush=True)

    published = ds.X[[list(ds.labels).index(l) for l in labels]]
    snr = np.array([r["mean"] / r["noise"] for r in rows])
    curve = np.array([r["curve"] for r in rows])
    cross = [profile_corr(rows[i]["columns"], rows[j]["columns"]) for i in range(len(rows)) for j in range(i)]
    clean = dict(zip(ds.labels, clean_mask(ds)))
    pd.DataFrame({"sample": labels, "clean": [bool(clean[l]) for l in labels],
                  "median_noise": [np.median(r["noise"]) for r in rows], "median_snr": np.median(snr, axis=1),
                  "median_neighbour_spread": [np.median(r["neighbour"]) for r in rows],
                  "column_excess": [float(r["column_excess"]) for r in rows],
                  "column_half_corr": [float(r["half_corr"]) for r in rows],
                  "noise_left_32x32": curve[:, -1]}).to_csv(RESULTS / "08_noise.csv", index=False, float_format="%.5g")
    out = {"samples": len(labels),
           "max_difference_from_published_means": float(max(np.abs(r["mean"] - p).max() for r, p in zip(rows, published))),
           "median_noise_reflectance": float(np.median([r["noise"] for r in rows])),
           "median_snr": float(np.median(snr)), "median_snr_above_2500nm": float(np.median(snr[:, ds.wavelengths > 2500])),
           "neighbour_spread_over_noise": float(np.median([np.median(r["neighbour"] / r["noise"]) for r in rows])),
           "adjacent_band_noise_correlation": float(np.median([r["band_corr"] for r in rows])),
           "blocks": BLOCKS, "noise_left_after_averaging": np.median(curve, axis=0).tolist(),
           "column_excess": float(np.median([r["column_excess"] for r in rows])),
           "column_profile_corr_within_sample_halves": float(np.median([r["half_corr"] for r in rows])),
           "column_profile_corr_between_samples": float(np.median(cross)) if cross else None}
    save_json("08_noise.json", out)
    for k, v in out.items():
        print(f"{k}: {v}")
    figure(ds.wavelengths, rows, curve)


def figure(wl, rows, curve):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, ink, grey = "#257de0", "#f47230", "#191919", "#666666"
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": grey, "xtick.color": grey,
                         "ytick.color": grey, "axes.edgecolor": "#c2c2c2", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.6})
    fig, (l, r) = plt.subplots(1, 2, figsize=(10, 3.9), constrained_layout=True)
    for key, colour, name in (("neighbour", orange, "Pixel-to-pixel spread (weave + noise)"),
                              ("noise", blue, "Estimated noise")):
        v = 100 * np.array([x[key] for x in rows])
        l.fill_between(wl, *np.percentile(v, [10, 90], axis=0), color=colour, alpha=0.18, lw=0)
        l.plot(wl, np.median(v, axis=0), color=colour, lw=2, label=name)
    l.set(yscale="log", xlabel="Wavelength (nm)", ylabel="Standard deviation (% reflectance)")
    l.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
    l.set_title("Fabric texture outweighs noise", loc="left", fontweight="bold")
    l.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    n = np.array(BLOCKS) ** 2
    r.fill_between(n, *np.percentile(100 * curve, [10, 90], axis=0), color=blue, alpha=0.18, lw=0)
    r.plot(n, 100 * np.median(curve, axis=0), color=blue, lw=2, marker="o", ms=6, label="Measured")
    r.plot(n, 100 / np.array(BLOCKS), color=grey, lw=1.5, ls="--", label="If pixels were independent")
    r.set(xscale="log", yscale="log", xlabel="Pixels averaged", ylabel="Noise left (% of one pixel)")
    r.set_xticks(n, [f"{v:,}" for v in n]); r.minorticks_off()
    r.set_yticks([100, 50, 20, 10, 5], ["100", "50", "20", "10", "5"])
    r.set_title("Averaging removes less noise than expected", loc="left", fontweight="bold")
    r.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    fig.savefig(RESULTS / "fig7_noise.png", dpi=170)


if __name__ == "__main__":
    main()
