"""Step 3: treat the preprocessing choices as a designed experiment.

Full factorial, 2 x 3 x 2 x 2 = 24 runs:
  absorbance (no / yes), Savitzky-Golay derivative (0 / 1 / 2, window 9),
  wavelength range (full 953-2548 nm / article 1411-2536 nm), SNV (no / yes).
Response: absolute error of each sample under nested leave-one-out (components chosen inside).
Each sample is a block, so differences between samples do not hide the factor effects.
Model: |error| ~ main effects + two-factor interactions + sample block; type II ANOVA.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from _common import RESULTS, save_json
from statsmodels.stats.anova import anova_lm

from otnir.data import clean_mask, load
from otnir.evaluate import r2, rmse
from otnir.grid import PLS_COMPONENTS, factorial
from otnir.nested import nested_loo

ds = load()
c = ds.subset(clean_mask(ds))
y = c.target("natural")
rows, runs = [], []
for levels, prep in factorial():
    p, _ = nested_loo([prep.apply(c.X, c.wavelengths)], y, "pls", PLS_COMPONENTS)
    runs.append({**levels, "prep": prep.name(), "rmse": rmse(y, p), "r2": r2(y, p)})
    for lab, yi, pi in zip(c.labels, y, p):
        rows.append({**levels, "sample": lab, "abs_err": abs(pi - yi)})
    print(f"{prep.name():35s} RMSE {runs[-1]['rmse']:6.2f}")

df = pd.DataFrame(rows)
df["absorbance"] = df["absorbance"].map({False: "R", True: "A"})
df["snv"] = df["snv"].map({False: "no", True: "yes"})
df["deriv"] = df["deriv"].astype(str)
fit = smf.ols("abs_err ~ (C(absorbance) + C(deriv) + C(band) + C(snv))**2 + C(sample)", data=df).fit()
aov = anova_lm(fit, typ=2)
aov = aov.drop(index="C(sample)")
aov["eta_sq_partial"] = aov["sum_sq"] / (aov["sum_sq"] + aov.loc["Residual", "sum_sq"])
aov.loc["Residual", "eta_sq_partial"] = np.nan
print(aov.round(4))

main = {f: df.groupby(f)["abs_err"].mean().round(3).to_dict() for f in ["absorbance", "deriv", "band", "snv"]}
pd.DataFrame(runs).sort_values("rmse").to_csv(RESULTS / "03_runs.csv", index=False)
aov.to_csv(RESULTS / "03_anova.csv")
save_json("03_experiment.json", {"main_effect_mean_abs_err": main,
                                 "anova": aov.reset_index().rename(columns={"index": "term"}).to_dict("records"),
                                 "best_runs": pd.DataFrame(runs).sort_values("rmse").head(5).to_dict("records")})
