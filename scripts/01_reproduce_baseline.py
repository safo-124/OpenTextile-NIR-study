"""Step 1: reproduce the PLS example in the OpenTextile-NIR data article.

Article: natural fibre content (cotton + wool + lyocell), absorbance, Savitzky-Golay (order 2,
window 9), 1411-2536 nm, SNV, PLS with 4 latent variables, leave-one-out, outliers and unknowns
excluded. Reported: RMSE 5.18 %, R2 0.9657, absolute errors 0.16 to 12.4 %.
"""
import numpy as np
from _common import save_json

from otnir.data import clean_mask, load
from otnir.evaluate import loo_predict, r2, rmse
from otnir.preprocess import ARTICLE, RAW

ds = load()
c = ds.subset(clean_mask(ds))
y = c.target("natural")
rows = []
for prep in (RAW, ARTICLE):
    A = prep.apply(c.X, c.wavelengths)
    for lv in range(1, 11):
        p = loo_predict(A, y, "pls", lv)
        e = np.abs(p - y)
        rows.append({"prep": prep.name(), "components": lv, "rmse": rmse(y, p), "r2": r2(y, p),
                     "max_abs_err": float(e.max()), "min_abs_err": float(e.min())})
art4 = next(r for r in rows if r["prep"] == ARTICLE.name() and r["components"] == 4)
print(f"n = {len(y)} samples, {ARTICLE.apply(c.X, c.wavelengths).shape[1]} bands")
print(f"Article chain, 4 components: RMSE {art4['rmse']:.2f} %, R2 {art4['r2']:.4f}, "
      f"abs errors {art4['min_abs_err']:.2f} to {art4['max_abs_err']:.2f} %")
print("Published:                    RMSE 5.18 %, R2 0.9657, abs errors 0.16 to 12.4 %")
save_json("01_baseline.json", {"n": int(len(y)), "published": {"rmse": 5.18, "r2": 0.9657, "max_abs_err": 12.4,
                                                              "min_abs_err": 0.16}, "rows": rows})
