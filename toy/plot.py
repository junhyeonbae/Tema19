"""Value gap V(R,G) - V(D,G) vs p: analytic true gap, analytic tau=0.7 expectile gap, and learned gaps."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import mdp

root = sys.argv[1] if len(sys.argv) > 1 else "results"
df = pd.read_csv(os.path.join(root, "main", "runs.csv"))

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {  # reference categorical slots 1-3, fixed order; marker shape as secondary encoding
    "meanTD_adam": ("#257de0", "o", "Mean TD (τ=0.5) + Adam", -0.012),
    "expectileTD_adam": ("#f47230", "s", "Expectile TD (τ=0.7) + Adam", 0.0),
    "expectileTD_sam": ("#00b894", "D", "Expectile TD (τ=0.7) + SAM (ρ=0.05)", 0.012),
}
ps = np.linspace(0.02, 0.98, 97)
gap_true = np.array([mdp.analytic_summary(p)["gap_true"] for p in ps])
gap_exp = np.array([mdp.analytic_summary(p)["gap_expectile"] for p in ps])

plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw=dict(width_ratios=[1.6, 1]))


def draw(ax, zoom):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.axhline(0, color=TEXT, lw=1.0, zorder=1)
    ax.plot(ps, gap_true, color=TEXT2, lw=2, label="Analytic true gap (expected value)")
    ax.plot(ps, gap_exp, color=TEXT2, lw=2, ls=(0, (4, 3)), label="Analytic τ=0.7 expectile fixed point")
    for m, (c, mk, lab, dx) in SERIES.items():
        d = df[df.method == m]
        g = d.groupby("p")["gap"].agg(["mean", "std"])
        dxs = dx * (0.25 if zoom else 1)
        ax.scatter(d.p + dxs, d.gap, s=10, color=c, alpha=0.35, lw=0, zorder=3)
        ax.errorbar(g.index + dxs, g["mean"], yerr=g["std"], fmt=mk, ms=7, color=c, mec="white", mew=1.2,
                    ecolor=c, elinewidth=1.5, capsize=3, zorder=4, label=lab + " (mean ± std, 5 seeds)")


ax = axes[0]
draw(ax, False)
ax.set_xlim(0, 1)
ax.set_xlabel("Shortcut success probability p")
ax.set_ylabel("Value gap  V(R,G) − V(D,G)")
ax.text(0.015, 0.15, "gap > 0 → chooses shortcut", color=TEXT2, fontsize=9, transform=ax.get_yaxis_transform())
ax.text(0.015, -0.55, "gap < 0 → chooses detour", color=TEXT2, fontsize=9, transform=ax.get_yaxis_transform())
ax.axvspan(0.40, 0.50, color="#f2f2f2", zorder=0)
ax.legend(loc="upper left", fontsize=8.2, frameon=False)
ax.set_title("Expectile TD reverses the route ranking at p=0.45; SAM does not undo it",
             loc="left", fontsize=11, color=TEXT)

ax = axes[1]  # p = 0.45 only, x = method (no p-offset, so the reference is a flat line)
ax.grid(True, axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
a = mdp.analytic_summary(0.45)
ax.axhline(a["gap_expectile"], color=TEXT2, lw=2, ls=(0, (4, 3)))
ax.text(1.5, a["gap_expectile"] + 0.004, "τ=0.7 expectile fixed point +0.5625", color=TEXT2, fontsize=9,
        ha="center", va="bottom")
for i, m in enumerate(("expectileTD_adam", "expectileTD_sam"), start=1):
    c, mk, lab, _ = SERIES[m]
    v = df[(df.method == m) & (df.p == 0.45)].gap
    jit = np.linspace(-0.08, 0.08, len(v))
    ax.scatter(i + jit - 0.18, v, s=22, color=c, alpha=0.55, lw=0, zorder=3)
    ax.errorbar([i], [v.mean()], yerr=[v.std()], fmt=mk, ms=8, color=c, mec="white", mew=1.2, ecolor=c,
                elinewidth=1.5, capsize=4, zorder=4)
    ax.text(i + 0.1, v.mean(), f"{v.mean():+.3f}", color=TEXT, fontsize=9, va="center")
ax.set_xlim(0.5, 2.5)
ax.set_xticks([1, 2], ["Expectile + Adam", "Expectile + SAM\n(ρ=0.05)"])
ax.set_ylabel("Value gap at p = 0.45")
ax.set_title("p = 0.45: SAM ends above the fixed point", loc="left", fontsize=11, color=TEXT)
ax.text(0.52, 0.505, "true gap −1.5 (off scale); all 10 runs choose the shortcut", color=TEXT2, fontsize=8.5)
ax.set_ylim(0.50, 0.64)

fig.tight_layout()
path = os.path.join(root, "gap_vs_p.png")
fig.savefig(path, dpi=160)
print("wrote", path)
