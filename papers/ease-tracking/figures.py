"""Regenerate both vector figures from E229 and E230. Run with Python 3."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs"
E229 = OUT / "ease_absolute_tracking_v1"
E230 = OUT / "ease_known_arm_tracking_v1"
NAVY, TEAL, RUST, GREY = "#16304B", "#00746B", "#B54A26", "#526275"
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "text.color": NAVY,
                     "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY})


def load(folder, file="results.json"):
    return json.loads((folder / file).read_bytes())


def style(ax):
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E2E8EE", linewidth=0.7)
    ax.axvline(0, color=NAVY, lw=1)


def comparison():
    comp = load(E229)["pooled"]["comparisons"]
    stats = [comp[k]["absolute_mm"] for k in
             ["position_32_0.0001", "increment_32_1e-06", "increment_12_0.0001"]]
    stats.append(load(E230)["overall"]["paired_mm"])
    fig, ax = plt.subplots(figsize=(7.45, 2.25))
    fig.subplots_adjust(left=.30, right=.84, bottom=.26, top=.84)
    style(ax)
    ax.set(xlim=(-3, 3), ylim=(-.45, 3.5), yticks=[3, 2, 1, 0],
           yticklabels=["Original position fit", "E120 statistics, direct fit",
                        "Selected fit, 20 families", "Selected fit, 4 designs"],
           xlabel="Ridge minus E120   /   mean tracking RMSE (mm)")
    ax.axhline(.5, color="#ACBAC5", linewidth=.7, linestyle="dashed")
    for i, row in enumerate(stats):
        y, x = 3-i, row["mean"]
        lo, hi = row["ci95"]
        c = TEAL if x < 0 else RUST
        ax.errorbar(x, y, xerr=[[x-lo], [hi-x]], fmt="o", color=c, ms=6, lw=2, capsize=3)
        ax.text(3.22, y, f"{x:+.2f}".replace("-", "−"), color=c, weight="bold", va="center")
    for x, label, col in [(-1.5, "Ridge lower", TEAL), (1.5, "E120 lower", RUST)]:
        ax.text(x, 3.72, label, color=col, ha="center", weight="bold")
    fig.savefig(HERE / "comparison.pdf", bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


def interaction():
    data = load(E229, "factor_results.json")
    assert data["order"] == ["increment_32_1e-06", "increment_12_1e-06",
                             "increment_32_0.0001", "increment_12_0.0001"]
    rows = data["rows"]
    families = sorted({r["family"] for r in rows})
    errors = np.array([[r["rmse_mm"] for r in rows if r["family"] == family]
                       for family in families])
    assert errors.shape == (20, 24, 4)
    means = errors.mean(axis=1)
    effects = means[:, [1, 3]] - means[:, [0, 2]]
    assert (effects[:, 0] > 0).all() and (effects[:, 1] < 0).all()
    print("12 minus 32, weak and strong penalties (mm)", effects.mean(axis=0))
    fig, ax = plt.subplots(figsize=(7.3, 2.42))
    fig.subplots_adjust(left=.23, right=.965, bottom=.28, top=.84)
    style(ax)
    ax.set(xlim=(-3, 3), ylim=(-.55, 1.55), yticks=[1, 0],
           yticklabels=[r"Penalty $10^{-6}$", r"Penalty $10^{-4}$"],
           xlabel="12 minus 32 transitions   /   mean tracking RMSE (mm)")
    for i, c in enumerate([RUST, TEAL]):
        a = np.sort(effects[:, i])
        offsets = (np.arange(len(a)) % 5 - 2) * .090
        ax.scatter(a, 1-i+offsets, color=c, s=24, linewidth=.4, edgecolor="white")
        ax.scatter(a.mean(), 1-i-.43, marker="D", color=NAVY, s=32)
        ax.text(a.mean()+.16, 1-i-.43, f"{a.mean():+.2f}".replace("-", "−"),
                weight="bold", va="center", fontsize=9)
    for x, label, col in [(-1.5, "Shorter history helps", TEAL), (1.5, "Shorter history hurts", RUST)]:
        ax.text(x, 1.57, label, color=col, ha="center", weight="bold")
    fig.savefig(HERE / "interaction.pdf", bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


if __name__ == "__main__":
    comparison()
    interaction()
