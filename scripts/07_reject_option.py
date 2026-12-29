"""Step 7: a reject option for a sorting line.

Training data is curated (the 57 clean samples); the line sees everything (all 68 known-composition samples).
For each of the 68 samples:
  * fit the article chain (PLS, 4 components) on the clean samples, leaving that sample out if it is clean;
  * place the sample's Hotelling T2 and Q residual within the reference distribution of the training samples,
    each training sample scored by a model fitted without it;
  * predict its natural fibre content.
A sample is accepted when both its T2 and Q lie below the chosen percentile of the reference. Sweeping the
percentile traces how much of the stream gets a number (coverage) against how good those numbers are.
"""
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from _common import save_json

from otnir.data import load
from otnir.evaluate import rmse
from otnir.preprocess import ARTICLE

LV = 4
ds = load()
k = ds.subset(ds.meta["flag"].ne("unknown").to_numpy())
A, y = ARTICLE.apply(k.X, k.wavelengths), k.target("natural")
is_out = k.meta["flag"].eq("outlier").to_numpy()
clean_idx = np.flatnonzero(~is_out)


def t2_q(model, X):
    T = model.transform(X)
    t2 = np.sum(T ** 2 / model.x_scores_.var(axis=0, ddof=1), axis=1)
    resid = (X - model._x_mean) - T @ model.x_loadings_.T
    return t2, np.sum(resid ** 2, axis=1)


pred, t2_rank, q_rank = np.empty(len(y)), np.empty(len(y)), np.empty(len(y))
for i in range(len(y)):
    train = clean_idx[clean_idx != i]
    model = PLSRegression(LV, scale=False).fit(A[train], y[train])
    pred[i] = np.ravel(model.predict(A[[i]]))[0]
    t2_i, q_i = t2_q(model, A[[i]])
    ref_t2, ref_q = np.empty(len(train)), np.empty(len(train))
    for j, s in enumerate(train):
        sub = train[train != s]
        m = PLSRegression(LV, scale=False).fit(A[sub], y[sub])
        ref_t2[j], ref_q[j] = (v[0] for v in t2_q(m, A[[s]]))
    t2_rank[i] = np.mean(ref_t2 < t2_i[0])
    q_rank[i] = np.mean(ref_q < q_i[0])

rank = np.maximum(t2_rank, q_rank)
curve = []
for pct in [0.80, 0.85, 0.90, 0.95, 0.975, 1.0001]:
    acc = rank < pct
    curve.append({"percentile": min(pct, 1.0), "coverage": float(acc.mean()), "accepted": int(acc.sum()),
                  "rmse_accepted": rmse(y[acc], pred[acc]),
                  "outliers_accepted": int((acc & is_out).sum()), "clean_accepted": int((acc & ~is_out).sum()),
                  "rmse_accepted_clean_only": rmse(y[acc & ~is_out], pred[acc & ~is_out]),
                  "max_abs_err_accepted": float(np.max(np.abs(pred[acc] - y[acc])))})
    c = curve[-1]
    print(f"limit {c['percentile']:5.3f}: accepts {c['accepted']:2d}/68 ({c['coverage']:.0%}), "
          f"RMSE on accepted {c['rmse_accepted']:5.2f} %, outliers accepted {c['outliers_accepted']}/11, "
          f"clean accepted {c['clean_accepted']}/57 (RMSE {c['rmse_accepted_clean_only']:.2f} %)")
save_json("07_reject_option.json", {"curve": curve, "labels": k.labels.tolist(), "true": y.tolist(),
                                    "pred": pred.tolist(), "rank": rank.tolist(), "is_outlier": is_out.tolist()})
