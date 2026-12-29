"""Step 9: how well the camera's column pattern can be removed, and patch averages for the noise experiment.

For every sample this stores the mean reflectance and mean noise residual of random square patches. The patch columns are
the same in every sample, so noise recorded in one image can be added to another without moving it on the sensor.
"""
import numpy as np

from _common import save_json
from _noise_data import CACHE, PATCHES, common_columns, labels, profiles
from otnir.cubes import CubeStore
from otnir.noise import averaging_curve, regression_noise
from otnir.stripes import learn, scale, variance_left

SIDES, N_PATCH, BLOCKS = (1, 4, 16, 64), 24, (1, 2, 4, 8, 16, 32)


def patch_means(a, rows, cols, b):
    return np.array([a[r:r + b, c:c + b].mean(axis=(0, 1), dtype=float) for r, c in zip(rows, cols)])


def main():
    names = labels()
    if not CubeStore().available() or not all((CACHE / f"{l}.npz").exists() for l in names):
        print("Image cubes or step 8 results not found, skipping")
        return
    P, M = profiles()
    x0, x1 = common_columns()
    left = variance_left(P, M)
    rng = np.random.default_rng(0)
    cols = {b: rng.integers(x0, x1 - b + 1, N_PATCH) for b in SIDES}
    PATCHES.mkdir(parents=True, exist_ok=True)
    store, before, after = CubeStore(), [], []
    for i, lab in enumerate(names):
        f = PATCHES / f"{lab}.npz"
        if not f.exists():
            roi, _ = store.roi(lab)
            noise, E = regression_noise(roi, 2)
            off = int(store.coords.loc[lab, "x_start"])
            r = np.random.default_rng([1, i])
            out = {"noise": noise}
            for b in SIDES:
                rows = r.integers(0, roi.shape[0] - b + 1, N_PATCH)
                out[f"cols{b}"] = cols[b]
                out[f"R{b}"] = patch_means(roi, rows, cols[b] - off, b)
                out[f"E{b}"] = patch_means(E, rows, cols[b] - off, b)
            E = E[:, x0 - off:x1 - off]
            out["before"] = averaging_curve(E, BLOCKS)
            E -= (learn(P, M, i) * scale(M[i])).astype(np.float32)  # pattern learned without this sample
            out["after"] = averaging_curve(E, BLOCKS)
            tmp = f.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **out)
            tmp.replace(f)
            print(f"{i + 1}/{len(names)} {lab}", flush=True)
        z = np.load(f)
        before.append(z["before"]); after.append(z["after"])
    out = {"samples": len(names), "column_variance_left_median": float(np.median(left)),
           "column_variance_left_p90": float(np.percentile(left, 90)), "column_variance_left_worst": float(left.max()),
           "blocks": BLOCKS, "noise_left_before": np.median(before, axis=0).tolist(),
           "noise_left_after": np.median(after, axis=0).tolist(), "independent": [1 / b for b in BLOCKS]}
    save_json("09_stripes.json", out)
    for k, v in out.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
