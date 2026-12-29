"""Step 20: figures of the NIST test (reads the tables written by steps 18 and 19)."""
import json

import matplotlib
import numpy as np
import pandas as pd

from _common import RESULTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY,
                     "ytick.color": GREY, "axes.edgecolor": "#c2c2c2", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.6})
DOT = dict(s=38, edgecolor="white", linewidth=0.8, zorder=3)


def predictions(t, reasons):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.9), sharex=True, sharey=True, constrained_layout=True)
    for ax, g, title in zip(axes, ("cloth", "loose fibres"), ("Cotton/polyester cloth", "NIST's own loose-fibre mixes")):
        s = t[t.group == g]
        ax.plot([0, 100], [0, 100], color=GREY, lw=1, ls=(0, (4, 3)), zorder=2)
        ax.scatter(s.label, s.pred, color=BLUE, **DOT)
        ax.set(xlabel="Cotton according to NIST's table (%)", xlim=(-5, 108), ylim=(-12, 168))
        ax.set_title(title, loc="left", fontweight="bold")
        ax.annotate("correct reading", (72, 72), xytext=(77, 55), color=GREY, fontsize=8.5)
    axes[0].set_ylabel("Prediction of the VTT-trained model (%)")
    axes[0].annotate("two cottons dyed\nsulphur black", (98, 154), ha="right", va="center", fontsize=8.5)
    e = reasons["errors"]
    axes[0].text(0, 118, f"RMSE {e['cloth']:.1f} points\n{e['cloth_without_sulphur_black']:.1f} without the two blacks", va="center")
    axes[1].text(0, 118, f"RMSE {e['loose']:.1f} points", va="center")
    fig.savefig(RESULTS / "fig13_nist_predictions.png", dpi=170)


def causes(face, hum, reasons):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12.6, 4.5), constrained_layout=True)
    names, marks = ("benchtop", "handheld S", "handheld F"), ((BLUE, "o"), (ORANGE, "s"), (AQUA, "^"))
    rng = np.random.default_rng(1)
    for x, s in enumerate(("D06", "D11", "D04", "B04")):
        for j, (n, (col, m)) in enumerate(zip(names, marks)):
            v = face[(face["sample"].str.startswith(s)) & (face.instrument == n)]["index"]
            a.scatter(x + (j - 1) * 0.24 + rng.uniform(-0.045, 0.045, len(v)), v, color=col, marker=m, label=n if x == 0 else None, **DOT)
    a.set_xticks(range(4), ["D06\n30 % cotton", "D11\n40 % modal", "D04\n50 % cotton", "B04\n50 % cotton\n(ordinary)"])
    a.set(ylabel="Cotton index of single repeats\n(0 = pure polyester, 100 = pure cotton)", ylim=(-5, 105))
    a.set_title("Three fabrics give two answers", loc="left", fontweight="bold")
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, handletextpad=0.2, columnspacing=1)

    d = hum.groupby("day")[["rh", "error"]].mean()
    b.scatter(hum.rh, hum.error, color="#b6d5f8", label="one fabric", **DOT)
    b.scatter(d.rh, d.error, color=BLUE, label="mean of a day", **(DOT | {"s": 60}))
    b.axhline(0, color=GREY, lw=1)
    b.set(xlabel="Humidity of the air on the measuring day (%)", ylabel="Error on pure cotton cloth (points)", ylim=(-5, 12))
    b.set_title("Pure cotton reads higher on humid days", loc="left", fontweight="bold")
    b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handletextpad=0.2)

    k = pd.DataFrame(reasons["components"])
    c.plot(k.components, k.cloth, color=ORANGE, lw=2, marker="s", ms=6, label="NIST cloth")
    c.plot(k.components, k.loose, color=AQUA, lw=2, marker="^", ms=7, label="NIST loose fibres")
    c.plot(k.components, k.vtt_leave_one_out, color=BLUE, lw=2, marker="o", ms=6, label="VTT, held out")
    c.set(xlabel="Number of PLS components", ylabel="Prediction error, RMSE (points)", ylim=(0, 30), xticks=range(1, 9))
    c.set_title("More components transfer worse", loc="left", fontweight="bold")
    c.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, handletextpad=0.4, columnspacing=1)
    fig.savefig(RESULTS / "fig14_nist_reasons.png", dpi=170)


def main():
    files = [RESULTS / f for f in ("18_nist_predictions.csv", "19_nist_repeats.csv", "19_nist_humidity.csv", "19_nist_reasons.json")]
    if not all(f.exists() for f in files):
        print("Step 18 or 19 results not found, skipping")
        return
    t, face, hum = (pd.read_csv(f) for f in files[:3])
    reasons = json.loads(files[3].read_text())
    predictions(t, reasons)
    causes(face, hum, reasons)


if __name__ == "__main__":
    main()
