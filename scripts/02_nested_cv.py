"""Step 2: honest error estimates with nested cross-validation.

The article picked 4 latent variables by looking at the same leave-one-out errors it reports.
Here every choice (components, ridge strength, and in the last setting the preprocessing too)
is made inside each training fold, so the reported error is for data the choices never saw.
"""
import time
from collections import Counter

import numpy as np
from _common import save_json

from otnir.data import clean_mask, load
from otnir.evaluate import r2, rmse
from otnir.grid import PLS_COMPONENTS, RIDGE_ALPHAS, factorial
from otnir.nested import nested_loo
from otnir.preprocess import ARTICLE

ds = load()
c = ds.subset(clean_mask(ds))
grid = factorial()
A_article = ARTICLE.apply(c.X, c.wavelengths)
A_grid = [p.apply(c.X, c.wavelengths) for _, p in grid]

results, preds = {}, {}
for target in ("natural", "cotton", "polyester"):
    y = c.target(target)
    settings = {
        "article chain, PLS, components chosen inside": ([A_article], "pls", PLS_COMPONENTS),
        "article chain, ridge, alpha chosen inside": ([A_article], "ridge", RIDGE_ALPHAS),
        "24 preprocessings, PLS, both chosen inside": (A_grid, "pls", PLS_COMPONENTS),
    }
    results[target] = {}
    for name, (As, kind, hypers) in settings.items():
        t = time.time()
        p, chosen = nested_loo(As, y, kind, hypers)
        picks = Counter(f"{grid[i][1].name() if len(As) > 1 else ARTICLE.name()} | {kind} {h}" for i, h in chosen)
        results[target][name] = {"rmse": rmse(y, p), "r2": r2(y, p), "max_abs_err": float(np.max(np.abs(p - y))),
                                 "most_common_choices": picks.most_common(3)}
        preds[f"{target} | {name}"] = p.tolist()
        print(f"{target:9s} | {name:45s} RMSE {rmse(y, p):5.2f}  R2 {r2(y, p):.3f}  ({time.time() - t:.0f} s)")

save_json("02_nested_cv.json", {"n": int(len(c.labels)), "labels": c.labels.tolist(), "results": results,
                                "predictions": preds})
