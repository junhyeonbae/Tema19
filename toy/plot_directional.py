"""Figures for the directional-perturbation follow-up.

gap_vs_rho.png : clean-model value gap vs rho at p=0.45 and p=0.80 (symlog y), with y=0, Adam baseline, true gap.
diagnostics.png: (a) perturbation-step dgap measured vs first-order g.eps; (b) clean-model bias per state at rho=0.05.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import mdp

d = sys.argv[1] if len(sys.argv) > 1 else "results/directional/main"
runs = pd.read_csv(os.path.join(d, "runs.csv"))
diag = pd.read_csv(os.path.join(d, "perturbation_diag.csv"))

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
# categorical slots in fixed order: 2 = expectile Adam, 3 = SAM (same as the earlier figure), 4 = up, 5 = down
COL = {"adam": "#f47230", "sam": "#00b894", "up": "#f2a600", "down": "#ee7fac"}
LAB = {"adam": "Adam", "sam": "Standard SAM (u = ∇L)", "up": "Upward (u = +∇V(R))", "down": "Downward (u = −∇V(R))"}
MK = {"sam": "D", "up": "^", "down": "v"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})

# ---------------------------------------------------------------- gap vs rho
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
for ax, p in zip(axes, (0.45, 0.80)):
    a = mdp.analytic_summary(p)
    r = runs[runs.p == p]
    adam = r[r.method == "adam"].gap
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1.0, linscale=1.6)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.axhline(0, color=TEXT, lw=1.1)
    ax.axhline(a["gap_true"], color=TEXT2, lw=2, label=f"true expected-value gap {a['gap_true']:+.2f}")
    ax.axhline(adam.mean(), color=COL["adam"], lw=2, ls=(0, (4, 3)),
               label=f"Adam baseline {adam.mean():+.3f} (5 seeds)")
    for m in ("sam", "up", "down"):
        g = r[r.method == m].groupby("rho").agg(mean=("gap", "mean"), std=("gap", "std"),
                                                 n_sc=("chooses_shortcut", "sum"))
        ax.errorbar(g.index, g["mean"], yerr=g["std"], color=COL[m], marker=MK[m], ms=7, mec="white", mew=1,
                    lw=2, capsize=3, label=LAB[m], zorder=3)
        for rho, row in g.iterrows():
            if p == 0.80 and row.n_sc == 5:   # p=0.80: only flag seeds that lost the (correct) shortcut
                continue
            ax.annotate(f"{int(row.n_sc)}/5", (rho, row["mean"]), xytext=(6, -10 if m == "up" else 4),
                        textcoords="offset points", fontsize=7.5, color=TEXT2)
    ax.text(0.0105, 0.12, "shortcut ↑", color=TEXT2, fontsize=8.5)
    ax.text(0.0105, -0.35, "detour ↓", color=TEXT2, fontsize=8.5)
    ax.set_xlabel("perturbation radius ρ (log)")
    ax.set_title(f"p = {p:.2f}  ({'detour is truly better' if a['gap_true'] < 0 else 'shortcut is truly better'})",
                 loc="left", fontsize=11, color=TEXT)
    ax.set_xticks([0.01, 0.05, 0.2, 0.5, 1.0], ["0.01", "0.05", "0.2", "0.5", "1"])
axes[0].set_ylabel("clean-model value gap  V(R,G) − V(D,G)  (symlog)")
axes[0].legend(loc="lower left", fontsize=8.3, frameon=False)
fig.suptitle("Clean (perturbation removed) value gap vs ρ, τ=0.7 expectile TD, 5 seeds (mean ± std). "
             "Labels: seeds choosing the shortcut (p=0.80: shown only when < 5/5)", x=0.01, ha="left", fontsize=11, color=TEXT)
fig.tight_layout()
fig.savefig(os.path.join(d, "gap_vs_rho.png"), dpi=160)
print("wrote", os.path.join(d, "gap_vs_rho.png"))

# ---------------------------------------------------------------- diagnostics
fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.0))
sub = diag[(diag.rho <= 0.2)]
for m in ("sam", "up", "down"):
    s = sub[sub.method == m]
    ax.scatter(s.pred_dgap, s.dgap, s=8, alpha=0.45, color=COL[m], lw=0, label=LAB[m])
lim = np.nanmax(np.abs(sub[["pred_dgap", "dgap"]].values)) * 1.05
ax.plot([-lim, lim], [-lim, lim], color=TEXT2, lw=1, ls=(0, (4, 3)))
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
ax.set_xlabel("first-order prediction  (∇V(R) − ∇V(D)) · ε")
ax.set_ylabel("measured Δgap from θ to θ+ε")
ax.set_title("(a) The perturbation itself is first-order (ρ ≤ 0.2, all logged steps)", loc="left", fontsize=11,
             color=TEXT)
ax.legend(loc="upper left", fontsize=8.3, frameon=False, markerscale=2)
ax.grid(True, color=GRID, lw=0.8)

Vs = mdp.expectile_fixed_point(0.45, 0.7)
dist = {n: (mdp.DETOUR_PATH[::-1].index(i) if i in mdp.DETOUR_PATH else mdp.FAIL_PATH[::-1].index(i))
        for i, n in enumerate(mdp.STATE_NAMES)}
r = runs[(runs.p == 0.45)]
bx.axhline(0, color=TEXT, lw=1)
for m, rho in (("sam", 0.05), ("up", 0.05), ("down", 0.05)):
    s = r[(r.method == m) & (r.rho == rho)]
    for chain, ls, states in (("detour", "-", ["d4", "d3", "d2", "d1", "D"]),
                              ("failure", (0, (3, 2)), [f"f{i}" for i in range(10, 0, -1)])):
        xs = [dist[n] for n in states]
        ys = [(s[f"V_{n}"] - Vs[mdp.STATE_NAMES.index(n)]).mean() for n in states]
        bx.plot(xs, ys, color=COL[m], ls=ls, lw=2, marker=MK[m], ms=5,
                label=f"{LAB[m].split(' (')[0]}, {chain} chain" if True else None)
    yR = (s["V_R"] - Vs[mdp.R]).mean()
    bx.scatter([dist["R"]], [yR], s=90, color=COL[m], edgecolor=TEXT, zorder=4)
    bx.annotate(f"R {yR:+.2f}", (dist["R"], yR), xytext=(6, -3), textcoords="offset points", fontsize=8.5,
                color=TEXT)
bx.set_xlabel("steps from the state to G along its chain (R: failure-branch distance)")
bx.set_ylabel("clean V − V*₀.₇ (analytic expectile fixed point)")
bx.set_title("(b) p = 0.45, ρ = 0.05: bias accumulates along bootstrap chains", loc="left", fontsize=11,
             color=TEXT)
bx.legend(loc="lower left", fontsize=7.8, frameon=False, ncol=1)
bx.grid(True, color=GRID, lw=0.8)
fig.tight_layout()
fig.savefig(os.path.join(d, "diagnostics.png"), dpi=160)
print("wrote", os.path.join(d, "diagnostics.png"))
