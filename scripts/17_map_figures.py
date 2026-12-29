"""Step 17: figures of the fibre maps (reads the maps written by step 16).

The detailed examples are picked by rule, not by eye: the clean textile with the median error, the one with the most
variation inside it, the one with the largest error, and the worst outlier that was and that was not flagged.
"""
import matplotlib
import numpy as np
import pandas as pd

from _common import RESULTS, ROOT
from otnir.data import DATA_DIR

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

INK, GREY = "#191919", "#666666"
SEQ = LinearSegmentedColormap.from_list("seq", ["#eaf3fe", "#b6d5f8", "#84b9f3", "#519ced", "#2370cd", "#0f4a96", "#0a2c5c"])
DIV = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
FLAG = ListedColormap(["#f18a59", "#e7e7e7"])
MAPS = DATA_DIR / "cache" / "16_maps"


def load_map(lab):
    return np.load(MAPS / f"{lab}_map.npz")


def photo(lab):
    from PIL import Image
    for folder in (DATA_DIR / "RGB", ROOT / "RGB"):
        f = folder / f"{lab}.jpg"
        if f.exists():
            return np.asarray(Image.open(f))[564:1180, 675:1278]


def mosaic(t):
    d = t[t.group == "clean"].sort_values(["label", "sample"]).reset_index(drop=True)
    fig, axes = plt.subplots(7, 8, figsize=(10.4, 10.6))
    fig.subplots_adjust(left=0.035, right=0.98, top=0.91, bottom=0.09, wspace=0.30, hspace=0.36)
    for ax, r in zip(axes.flat, d.itertuples()):
        z = load_map(r.sample)["pred"]
        h, w = z.shape
        im = ax.imshow(z, cmap=SEQ, vmin=0, vmax=100, interpolation="nearest", aspect="auto", extent=(0, 1, 0, 1))
        ax.add_patch(Rectangle((-0.12, 0), 0.09, 1, color=SEQ(r.label / 100), clip_on=False, lw=0))
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{r.label:.0f} → {r.predicted:.0f}{'' if r.covered else ' ✕'}", fontsize=9.5, color=INK, pad=3)
    fig.text(0.02, 0.972, "Natural fibre maps of 56 textiles, each predicted by a model that never saw it", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.02, 0.948, "Label → mean prediction (%). The strip left of each map shows the label's colour. ✕: label outside the 90 % interval.",
             fontsize=9.5, color=GREY)
    cb = fig.colorbar(im, cax=fig.add_axes([0.3, 0.045, 0.4, 0.013]), orientation="horizontal")
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=9, colors=GREY)
    cb.set_label("Natural fibre (%)", fontsize=9, color=GREY)
    fig.savefig(RESULTS / "fig10_fibre_maps.png", dpi=150)


def examples(t):
    c, o = t[t.group == "clean"].copy(), t[t.group == "outlier"].copy()
    c["a"], o["a"] = c.error.abs(), o.error.abs()
    picks = [("Typical", c.iloc[(c.a - c.a.median()).abs().argsort().iloc[0]]), ("Most varied", c.loc[c.spread_within.idxmax()]),
             ("Largest error", c.loc[c.a.idxmax()]), ("Outlier, flagged", o.loc[o[o.share_flagged > 0.5].a.idxmax()]),
             ("Outlier, missed", o.loc[o[o.share_flagged <= 0.5].a.idxmax()])]
    fig, axes = plt.subplots(4, 5, figsize=(10.4, 9.2))
    fig.subplots_adjust(left=0.105, right=0.885, top=0.85, bottom=0.03, wspace=0.06, hspace=0.08)
    for j, (name, r) in enumerate(picks):
        z = load_map(r["sample"])
        img = photo(r["sample"])
        if img is not None:
            axes[0, j].imshow(img, aspect="auto")
        a = axes[1, j].imshow(z["pred"], cmap=SEQ, vmin=0, vmax=100, interpolation="nearest", aspect="auto")
        b = axes[2, j].imshow(z["pred"] - z["pred"].mean(), cmap=DIV, vmin=-10, vmax=10, interpolation="nearest", aspect="auto")
        axes[3, j].imshow(z["judge"], cmap=FLAG, vmin=0, vmax=1, interpolation="nearest", aspect="auto")
        axes[0, j].set_title(f"{name}\n{r['sample'].replace('sample_', 'Sample ')}\nLabel {r.label:.0f}\nPredicted {r.predicted:.0f} ± {r.half_width_90:.0f}",
                             fontsize=9, color=INK)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
        for s in ax.spines.values():
            s.set_visible(False)
    for i, name in enumerate(("Photo", "Natural fibre\n(%)", "Difference\nfrom the\ntextile's mean", "Can the model\njudge it?")):
        axes[i, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=9, color=GREY, labelpad=8)
    for i, im in ((1, a), (2, b)):
        p = axes[i, -1].get_position()
        cb = fig.colorbar(im, cax=fig.add_axes([p.x1 + 0.015, p.y0 + 0.015, 0.012, p.height - 0.03]))
        cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8, colors=GREY)
    p = axes[3, -1].get_position()
    fig.legend(handles=[Patch(color="#e7e7e7", label="Yes"), Patch(color="#f18a59", label="No")], loc="center left",
               bbox_to_anchor=(p.x1 + 0.005, (p.y0 + p.y1) / 2), frameon=False, fontsize=9)
    fig.text(0.02, 0.965, "Where the maps work, and where they fail", fontsize=13, fontweight="bold", color=INK)
    fig.savefig(RESULTS / "fig11_map_examples.png", dpi=150)


def drift():
    z = np.load(MAPS / "profiles.npz")
    plt.rcParams.update({"font.size": 9, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY, "axes.edgecolor": "#c2c2c2"})
    fig, ax = plt.subplots(figsize=(7, 3.7), constrained_layout=True)
    for key, colour, name in (("across", "#257de0", "Across the camera's line"), ("along", "#f47230", "Along the scan")):
        Q = z[key]
        n = np.isfinite(Q).sum(axis=0)
        x = np.flatnonzero(n >= 50)
        m, se = np.nanmean(Q[:, x], axis=0), np.nanstd(Q[:, x], axis=0, ddof=1) / np.sqrt(n[x])
        ax.fill_between(x, m - 1.96 * se, m + 1.96 * se, color=colour, alpha=0.2, lw=0)
        ax.plot(x, m, color=colour, lw=2, label=name)
    ax.set(xlabel="Pixel position", ylabel="Mean difference from the\ntextile's average (points)", ylim=(-2, 2.5))
    ax.grid(color="#e7e7e7", lw=0.6); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Predictions drift across the camera's line, not along the scan", loc="left", fontweight="bold", color=INK)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(RESULTS / "fig12_position_drift.png", dpi=170)


def main():
    path = RESULTS / "16_maps.csv"
    if not path.exists() or not MAPS.is_dir():
        print("Step 16 results not found, skipping")
        return
    t = pd.read_csv(path)
    drift()
    mosaic(t)
    examples(t)


if __name__ == "__main__":
    main()
