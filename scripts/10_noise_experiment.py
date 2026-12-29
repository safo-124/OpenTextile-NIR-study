"""Step 10: what does more camera noise do to the fibre prediction, and does it matter how the noise is simulated?

Factors: patch size (pixels averaged), noise level (multiple of the recorded noise), noise structure and stripe removal.
Both structures have the same variance per pixel and band:
  independent  random numbers, unrelated between pixels, columns and bands (the usual shortcut)
  recorded     the noise residual of another sample, taken at the same sensor columns
The article's chain (4 PLS components) is trained and tested under the same condition. All patches of a textile are held
out together, and so is its contribution to the stripe pattern.
"""
import itertools

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from _common import RESULTS, save_json
from _noise_data import PATCHES, common_columns, labels, noisy_patches, setup
from otnir.evaluate import make_model
from otnir.preprocess import ARTICLE
from otnir.stripes import learn, scale

SIDES, LEVELS, REPEATS, FLOOR = (1, 4, 16, 64), (1, 2, 4, 8), 3, 1e-3


def stripe_patches(pattern, cols, b):
    """Average the pattern over the columns of each patch."""
    x0 = common_columns()[0]
    return np.array([pattern[c - x0:c - x0 + b].mean(axis=0) for c in cols])


def run(b, level, structure, removal, repeat, S):
    wl, names, use, y, P, M = S
    X, strength, cols = noisy_patches(b, level, structure, repeat, S)
    n, m, nb = X.shape
    clipped = 0
    pred = np.empty((n, m))
    band = ARTICLE.mask(wl)
    for i in range(n):
        Z = X
        if removal:
            Z = X - stripe_patches(learn(P, M, use[i]), cols, b)[None] * strength[:, None, :]
        clipped += (Z[i][:, band] < FLOOR).sum()
        A = ARTICLE.apply(np.clip(Z, FLOOR, None).reshape(-1, nb), wl).reshape(n, m, -1)
        tr = np.arange(n) != i
        model = make_model("pls", 4).fit(A[tr].reshape(-1, A.shape[2]), np.repeat(y[tr], m))
        pred[i] = np.ravel(model.predict(A[i]))
    return {"side": b, "level": level, "structure": structure, "removal": removal, "repeat": repeat,
            "mse": ((pred - y[:, None]) ** 2).mean(axis=1), "var": pred.var(axis=1, ddof=1),
            "bias2": (pred.mean(axis=1) - y) ** 2, "clipped": clipped / (n * m * band.sum())}


def main():
    names = labels()
    if not all((PATCHES / f"{l}.npz").exists() for l in names):
        print("Patch files not found, skipping (run step 9 first)")
        return
    S = setup()
    jobs = []
    for b, level, s, d in itertools.product(SIDES, LEVELS, ("independent", "recorded"), (False, True)):
        if level == 1:
            if s == "recorded":
                jobs.append((b, 1, s, d, 0))  # nothing added, so structure and repeats do not apply
        else:
            jobs += [(b, level, s, d, r) for r in range(REPEATS)]
    res = Parallel(n_jobs=3, verbose=5)(delayed(run)(*j, S) for j in jobs)

    def get(field, b, level, s, d):
        s = "recorded" if level == 1 else s
        return np.mean([r[field] for r in res if (r["side"], r["level"], r["structure"], r["removal"]) == (b, level, s, d)], axis=0)

    rows = []
    for b, level, s, d in itertools.product(SIDES, LEVELS, ("independent", "recorded"), (False, True)):
        if level == 1 and s == "independent":
            continue
        rows.append({"pixels": b * b, "noise_level": level, "structure": "none added" if level == 1 else s, "stripe_removal": d,
                     "rmse": np.sqrt(get("mse", b, level, s, d).mean()),
                     "spread_within_textile": np.sqrt(get("var", b, level, s, d).mean()),
                     "rmse_textile_mean": np.sqrt(get("bias2", b, level, s, d).mean()),
                     "clipped_share": float(get("clipped", b, level, s, d))})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "10_noise_experiment.csv", index=False, float_format="%.4g")
    print(table.round(3).to_string())

    # paired bootstrap over textiles: difference in RMSE and in within-textile spread
    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(S[2]), (4000, len(S[2])))

    def compare(b, level, a, c):
        out = {"pixels": b * b, "noise_level": level}
        for field, name in (("mse", "rmse"), ("var", "spread")):
            u, v = get(field, b, level, *a), get(field, b, level, *c)
            boot = np.sqrt(v[pick].mean(axis=1)) - np.sqrt(u[pick].mean(axis=1))
            out[name] = [float(np.sqrt(v.mean()) - np.sqrt(u.mean())), *map(float, np.percentile(boot, [2.5, 97.5]))]
        return out

    out = {"textiles": len(S[2]), "patches_per_textile": 24, "repeats": REPEATS,
           "recorded_minus_independent": [compare(b, l, ("independent", False), ("recorded", False)) for b in SIDES for l in LEVELS[1:]],
           "removal_minus_none": [compare(b, l, ("recorded", False), ("recorded", True)) for b in SIDES for l in LEVELS]}
    save_json("10_noise_experiment.json", out)
    for key in ("recorded_minus_independent", "removal_minus_none"):
        print("\n" + key)
        for r in out[key]:
            print(r["pixels"], r["noise_level"], "rmse %+.2f [%+.2f, %+.2f]" % tuple(r["rmse"]), " spread %+.2f [%+.2f, %+.2f]" % tuple(r["spread"]))


if __name__ == "__main__":
    main()
