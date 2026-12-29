"""Step 11: figure for the noise experiment (reads the table written by step 10)."""
import matplotlib
import pandas as pd

from _common import RESULTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
RAMP = {1: "#0e3d7e", 16: "#2370cd", 256: "#519ced", 4096: "#84b9f3"}


def main():
    path = RESULTS / "10_noise_experiment.csv"
    if not path.exists():
        print("Step 10 results not found, skipping")
        return
    t = pd.read_csv(path)
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY,
                         "ytick.color": GREY, "axes.edgecolor": "#c2c2c2", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.6})
    fig, (l, r) = plt.subplots(1, 2, figsize=(10, 4.1), constrained_layout=True)
    base = t[t.structure == "none added"]
    for p, colour in RAMP.items():
        d = pd.concat([base, t[t.structure == "recorded"]])
        d = d[(d.pixels == p) & ~d.stripe_removal].sort_values("noise_level")
        l.plot(d.noise_level, d.rmse, color=colour, lw=2, marker="o", ms=6, label=f"{p:,}")
    l.set(xscale="log", xlabel="Camera noise (times the recorded level)", ylabel="Prediction error, RMSE (% natural fibre)", ylim=(0, 8))
    l.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"]); l.minorticks_off()
    l.set_title("Averaging makes predictions robust to noise", loc="left", fontweight="bold")
    l.legend(title="Pixels averaged", frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4)

    x = sorted(t.pixels.unique())
    get = lambda d: d.set_index("pixels").loc[x, "spread_within_textile"]
    noisy = t[t.noise_level == 8]
    for s, removal, colour, name in (("independent", False, BLUE, "Simple random noise"), ("recorded", False, ORANGE, "Recorded noise"),
                                     ("recorded", True, AQUA, "Recorded noise, stripes removed")):
        r.plot(x, get(noisy[(noisy.structure == s) & (noisy.stripe_removal == removal)]), color=colour, lw=2, marker="o", ms=6, label=name)
    r.plot(x, get(base[~base.stripe_removal]), color=GREY, lw=1.5, ls="--", label="No noise added")
    r.set(xscale="log", xlabel="Pixels averaged", ylabel="Spread within one textile (% natural fibre)", ylim=(0, 4.4))
    r.set_xticks(x, [f"{v:,}" for v in x]); r.minorticks_off()
    r.set_title("Simple random noise hides the effect (noise × 8)", loc="left", fontweight="bold")
    r.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    fig.savefig(RESULTS / "fig8_noise_experiment.png", dpi=170)


if __name__ == "__main__":
    main()
