"""Step 4: the 11 flagged outliers, and whether dark samples are harder.

The article defined its outliers with the same PLS chain: samples whose error exceeded 3 standard
deviations were removed, three times over. That makes the reported 5.18 % an error on samples the
model already fits. Here:
  a) the clean-data model predicts the 11 outliers it never saw;
  b) an honest operational estimate: each of the 68 known-composition samples is held out in turn,
     the outlier rule is run on the training samples only, then the held-out sample is predicted;
  c) can the spectra alone flag the outliers (Hotelling T2 and Q residual of the PLS model)?
  d) do darker samples (lower mean reflectance) get larger errors?
"""
import json

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import LeaveOneOut
from _common import RESULTS, save_json

from otnir.data import clean_mask, load
from otnir.evaluate import cv_predict, inner_cv, loo_predict, r2, rmse
from otnir.grid import PLS_COMPONENTS
from otnir.preprocess import ARTICLE

ds = load()
known = ds.meta["flag"].ne("unknown").to_numpy()
k = ds.subset(known)
A = ARTICLE.apply(k.X, k.wavelengths)
y = k.target("natural")
is_out = k.meta["flag"].eq("outlier").to_numpy()
clean = ~is_out
print(f"known composition: {len(y)}, flagged outliers: {is_out.sum()}")

# a) clean model -> outliers
m = PLSRegression(4, scale=False).fit(A[clean], y[clean])
p_out = np.ravel(m.predict(A[is_out]))
err_out = np.abs(p_out - y[is_out])
print(f"a) outliers predicted by the clean model: mean |error| {err_out.mean():.1f} %, "
      f"range {err_out.min():.1f} to {err_out.max():.1f} %")


# b) outlier rule inside the training folds only
def article_outlier_rule(A_tr, y_tr, passes=3, lv=4):
    keep = np.ones(len(y_tr), bool)
    for _ in range(passes):
        idx = np.flatnonzero(keep)
        e = np.abs(loo_predict(A_tr[idx], y_tr[idx], "pls", lv) - y_tr[idx])
        bad = e > 3 * e.std()
        if not bad.any():
            break
        keep[idx[bad]] = False
    return keep


pred = np.empty(len(y))
for tr, te in LeaveOneOut().split(A):
    keep = article_outlier_rule(A[tr], y[tr])
    At, yt = A[tr][keep], y[tr][keep]
    lv = min(PLS_COMPONENTS, key=lambda h: rmse(yt, cv_predict(At, yt, "pls", h, inner_cv(0))))
    pred[te] = np.ravel(PLSRegression(lv, scale=False).fit(At, yt).predict(A[te]))
b = {"all_68": {"rmse": rmse(y, pred), "r2": r2(y, pred)},
     "clean_57": {"rmse": rmse(y[clean], pred[clean]), "r2": r2(y[clean], pred[clean])},
     "outliers_11": {"rmse": rmse(y[is_out], pred[is_out])}}
print(f"b) honest, all 68: RMSE {b['all_68']['rmse']:.2f} % (R2 {b['all_68']['r2']:.3f}); "
      f"clean 57: {b['clean_57']['rmse']:.2f} %; outliers 11: {b['outliers_11']['rmse']:.2f} %")


# c) spectral outlier statistics: leave-one-out on clean samples gives the reference distribution
def t2_q(model, X):
    T = model.transform(X)
    var = model.x_scores_.var(axis=0, ddof=1)
    t2 = np.sum(T ** 2 / var, axis=1)
    Xc = X - model._x_mean
    resid = Xc - T @ model.x_loadings_.T
    return t2, np.sum(resid ** 2, axis=1)


Ac, yc = A[clean], y[clean]
t2_ref, q_ref = np.empty(len(yc)), np.empty(len(yc))
for tr, te in LeaveOneOut().split(Ac):
    mm = PLSRegression(4, scale=False).fit(Ac[tr], yc[tr])
    t2_ref[te], q_ref[te] = t2_q(mm, Ac[te])
t2_o, q_o = t2_q(m, A[is_out])
t2_lim, q_lim = np.percentile(t2_ref, 95), np.percentile(q_ref, 95)
flag_o = (t2_o > t2_lim) | (q_o > q_lim)
flag_c = (t2_ref > t2_lim) | (q_ref > q_lim)
print(f"c) spectral flags (95th percentile of clean leave-one-out T2 or Q): outliers {flag_o.sum()}/{is_out.sum()}, "
      f"clean {flag_c.sum()}/{clean.sum()}")

# d) brightness vs error (nested article-chain predictions from step 2)
s2 = json.loads((RESULTS / "02_nested_cv.json").read_text())
p_nat = np.array(s2["predictions"]["natural | article chain, PLS, components chosen inside"])
c = ds.subset(clean_mask(ds))
err_c = np.abs(p_nat - c.target("natural"))
bright_c = c.X.mean(axis=1)
rho, p_rho = spearmanr(bright_c, err_c)
bright_k = k.X.mean(axis=1)
u = mannwhitneyu(bright_k[is_out], bright_k[clean])
dark_words = k.meta["Color"].str.contains("black|dark", case=False, na=False).to_numpy()
print(f"d) clean samples: Spearman rho(mean reflectance, |error|) = {rho:.2f} (p = {p_rho:.3f}); "
      f"median reflectance outliers {np.median(bright_k[is_out]):.3f} vs clean {np.median(bright_k[clean]):.3f} "
      f"(Mann-Whitney p = {u.pvalue:.3f}); 'black/dark' in colour: outliers {dark_words[is_out].sum()}/11, "
      f"clean {dark_words[clean].sum()}/{clean.sum()}")

save_json("04_outliers_and_errors.json", {
    "a_clean_model_on_outliers": {"labels": k.labels[is_out].tolist(), "true": y[is_out].tolist(),
                                  "pred": p_out.tolist(), "mean_abs_err": float(err_out.mean())},
    "b_honest_operational": b,
    "c_spectral_flags": {"outliers_flagged": int(flag_o.sum()), "outliers": int(is_out.sum()),
                         "clean_flagged": int(flag_c.sum()), "clean": int(clean.sum()),
                         "t2_limit": float(t2_lim), "q_limit": float(q_lim),
                         "clean_t2": t2_ref.tolist(), "clean_q": q_ref.tolist(),
                         "per_outlier": [{"label": l, "t2": float(t), "q": float(q), "flagged": bool(f)}
                                         for l, t, q, f in zip(k.labels[is_out], t2_o, q_o, flag_o)]},
    "d_brightness": {"spearman_rho": float(rho), "p": float(p_rho),
                     "median_reflectance_outliers": float(np.median(bright_k[is_out])),
                     "median_reflectance_clean": float(np.median(bright_k[clean])),
                     "mannwhitney_p": float(u.pvalue),
                     "dark_colour_outliers": int(dark_words[is_out].sum()),
                     "dark_colour_clean": int(dark_words[clean].sum())},
    "honest_predictions_68": {"labels": k.labels.tolist(), "true": y.tolist(), "pred": pred.tolist(),
                              "is_outlier": is_out.tolist()},
})
