"""Step 14: figure for the band-reduction results (reads the tables written by steps 12 and 13)."""
import matplotlib
import pandas as pd

from _common import RESULTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#666666"


def main():
    a, b = RESULTS / "12_bands.csv", RESULTS / "13_bands_and_noise.csv"
    if not (a.exists() and b.exists()):
        print("Step 12 or 13 results not found, skipping")
        return
    t, u = pd.read_csv(a), pd.read_csv(b)
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY,
                         "ytick.color": GREY, "axes.edgecolor": "#c2c2c2", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.6})
    fig, (l, r) = plt.subplots(1, 2, figsize=(10, 4.1), constrained_layout=True)
    for rng, how, colour, name in (("1411-2536", "even, snv", BLUE, "1411–2536 nm, equal bands"),
                                   ("953-1700", "even, centre", ORANGE, "953–1700 nm, equal bands"),
                                   ("953-1700", "chosen", AQUA, "953–1700 nm, chosen bands")):
        d = t[(t.range_nm == rng) & (t.bands == how)].sort_values("k")
        l.plot(d.k, d.rmse, color=colour, lw=2, marker="o", ms=6, label=name)
    l.set(xscale="log", xlabel="Number of bands", ylabel="Prediction error, RMSE (% natural fibre)", ylim=(0, 16))
    ticks = [2, 3, 5, 8, 15, 25, 50, 100, 200]
    l.set_xticks(ticks, [str(v) for v in ticks]); l.minorticks_off()
    l.set_title("Fifteen wide bands do as well as all 203", loc="left", fontweight="bold")
    l.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

    d = u[(u.bands == "even") & (u.noise_level == 8)].sort_values("k")
    for px, colour, name in ((1, ORANGE, "Single pixels"), (256, BLUE, "256 pixels averaged")):
        e = d[d.pixels == px]
        r.plot(e.k, e.rmse, color=colour, lw=2, marker="o", ms=6, label=name)
    r.set(xscale="log", xlabel="Number of equal bands, 1411–2536 nm", ylabel="Prediction error, RMSE (% natural fibre)", ylim=(0, 8.5))
    r.set_xticks([8, 15, 25, 203], ["8", "15", "25", "203"]); r.minorticks_off()
    r.set_title("Wide bands resist noise better (noise × 8)", loc="left", fontweight="bold")
    r.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    fig.savefig(RESULTS / "fig9_bands.png", dpi=170)


if __name__ == "__main__":
    main()
