"""Step 5: figures for the README (static PNG, light background)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.cross_decomposition import PLSRegression
from _common import RESULTS

from otnir.data import clean_mask, load
from otnir.preprocess import ARTICLE

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = LinearSegmentedColormap.from_list("blue", ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 160, "savefig.bbox": "tight"})

ds = load()
c = ds.subset(clean_mask(ds))
y = c.target("natural")

# 1. spectra coloured by natural fibre content
fig, ax = plt.subplots(figsize=(8, 4))
order = np.argsort(y)
for i in order:
    ax.plot(c.wavelengths, c.X[i], color=SEQ(y[i] / 100), lw=1.0, alpha=0.9)
ax.axvspan(*ARTICLE.band, color="#efefef", zorder=0, lw=0)
ax.text(ARTICLE.band[0] + 15, 0.11, "range used by the model (1411 to 2536 nm)", color=INK2, fontsize=9, va="bottom")
sm = plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 100))
fig.colorbar(sm, ax=ax, pad=0.01).set_label("Natural fibre content (%)", color=INK2)
ax.set(xlabel="Wavelength (nm)", ylabel="Reflectance", title="Mean SWIR spectra of the 57 clean samples")
ax.title.set_color(INK)
fig.savefig(RESULTS / "fig1_spectra.png"); plt.close(fig)

# 2. predicted vs true: nested predictions for clean samples, clean model on the 11 outliers
s2 = json.loads((RESULTS / "02_nested_cv.json").read_text())
p_clean = np.array(s2["predictions"]["natural | article chain, PLS, components chosen inside"])
s4 = json.loads((RESULTS / "04_outliers_and_errors.json").read_text())
a = s4["a_clean_model_on_outliers"]
fig, ax = plt.subplots(figsize=(5.6, 5.4))
ax.plot([-15, 105], [-15, 105], color=AXIS, lw=1, zorder=1)
ax.scatter(y, p_clean, s=42, color=BLUE, edgecolor="white", linewidth=1.2, zorder=3, label="57 clean samples (nested cross-validation)")
ax.scatter(a["true"], a["pred"], s=42, color=ORANGE, edgecolor="white", linewidth=1.2, zorder=3, marker="D",
           label="11 flagged outliers (predicted by the clean model)")
notes = {"sample_34-1": ("black, very glossy", (7, -3), "left"), "sample_25-1": ("contains wool", (-8, 4), "right"),
         "sample_9-1": ("contains wool", (-8, -12), "right")}
for lab, t, p in zip(a["labels"], a["true"], a["pred"]):
    if lab in notes:
        text, off, ha = notes[lab]
        ax.annotate(text, (t, p), xytext=off, textcoords="offset points", fontsize=8.5, color=INK2, ha=ha)
ax.set(xlim=(-15, 105), ylim=(-15, 105), xlabel="Label: natural fibre content (%)", ylabel="Predicted (%)",
       title="Natural fibre content, held-out predictions")
ax.legend(loc="upper left", frameon=False, fontsize=8.5)
fig.savefig(RESULTS / "fig2_predicted_vs_label.png"); plt.close(fig)

# 3. the 24-run preprocessing experiment
runs = pd.read_csv(RESULTS / "03_runs.csv").sort_values("rmse", ascending=False).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7.2, 6.4))
for snv, col, lab in ((True, BLUE, "with SNV"), (False, ORANGE, "without SNV")):
    sel = runs["snv"] == snv
    ax.scatter(runs.loc[sel, "rmse"], runs.index[sel], s=48, color=col, edgecolor="white", linewidth=1.2, zorder=3, label=lab)
ticks = runs["prep"].str.replace("/SNV", "").str.replace("/noSNV", "")
ticks = [t + "  (article)" if p == ARTICLE.name() else t for t, p in zip(ticks, runs["prep"])]
ax.set_yticks(runs.index, ticks, fontsize=8)
ax.set(xlabel="Held-out RMSE, natural fibre content (%)", title="24 preprocessing chains, nested cross-validation")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper right", frameon=False)
ax.text(0.99, 0.82, "A = absorbance, R = reflectance\nSG9 = smoothing (window 9)\nd1, d2 = first, second derivative",
        transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK2)
fig.savefig(RESULTS / "fig3_preprocessing_experiment.png"); plt.close(fig)

# 4. regression coefficients of the article chain
A = ARTICLE.apply(c.X, c.wavelengths)
m = PLSRegression(4, scale=False).fit(A, y)
wl = c.wavelengths[ARTICLE.mask(c.wavelengths)]
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.axhline(0, color=AXIS, lw=1)
ax.plot(wl, np.ravel(m.coef_), color=BLUE, lw=2)
ax.set(xlabel="Wavelength (nm)", ylabel="Coefficient", title="PLS regression coefficients (4 components, all 57 clean samples)")
fig.savefig(RESULTS / "fig4_coefficients.png"); plt.close(fig)

# 5. spectral outlier check
cf = s4["c_spectral_flags"]
po = cf["per_outlier"]
fig, ax = plt.subplots(figsize=(5.8, 4.6))
ax.axvline(cf["t2_limit"], color=AXIS, lw=1, ls="--"); ax.axhline(cf["q_limit"], color=AXIS, lw=1, ls="--")
ax.scatter(cf["clean_t2"], cf["clean_q"], s=34, color=BLUE, edgecolor="white", linewidth=1.0, zorder=2,
           label="57 clean samples (each left out of its model)")
ax.scatter([o["t2"] for o in po], [o["q"] for o in po], s=46, marker="D", color=ORANGE, edgecolor="white", linewidth=1.2,
           zorder=3, label="11 flagged outliers")
ax.set(xscale="log", yscale="log", xlabel="Hotelling T²", ylabel="Q residual",
       title="Do the outliers look unusual in the spectra?")
for o in po:
    num = o["label"].replace("sample_", "").replace("-1", "")
    off, ha = ((-6, 3), "right") if num == "66" else ((5, 3), "left")
    ax.annotate(num, (o["t2"], o["q"]), xytext=off, textcoords="offset points", fontsize=8, color=INK2, ha=ha)
ax.text(cf["t2_limit"] * 1.1, ax.get_ylim()[0] * 1.3, "95 % limits from clean samples", fontsize=8, color=INK2)
ax.legend(loc="upper left", frameon=False, fontsize=8.5)
fig.savefig(RESULTS / "fig5_outlier_check.png"); plt.close(fig)
print("figures written")
