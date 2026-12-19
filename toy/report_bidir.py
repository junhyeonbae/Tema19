"""Summary tables and figure for results/bidirectional_sam/main."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else "results/bidirectional_sam/main"
E = pd.read_csv(os.path.join(d, "eval_runs.csv"))
C = pd.read_csv(os.path.join(d, "bidir_choice_stats.csv"))
G = pd.read_csv(os.path.join(d, "bidir_diag.csv"))
ORDER = ["adam", "sam", "up", "bidir"]
CONDS = ["main_p033_L10", "fav_p080_L10"]
out = []


def emit(title, t):
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.4g}".format):
        s = f"### {title}\n\n```\n{t.to_string()}\n```\n"
    print(s)
    out.append(s)


E["mo"] = E.method.map(ORDER.index)
E["co"] = E.cond.map(CONDS.index)
g = E.sort_values(["co", "mo"]).groupby(["cond", "method"], sort=False)
emit("Directional sharpness on d_R (held-out batch, analytic frozen tau=0.7 target, rho_eval=0.05), mean over 5 seeds",
     g.agg(L0=("L0", "mean"), dL_minus=("dL_minus", "mean"), dL_plus=("dL_plus", "mean"),
           dirsharp_max=("dirsharp_max", "mean"), dirsharp_std=("dirsharp_max", "std"),
           dR_curv_hvp=("dR_curv_hvp", "mean"), dR_curv_std=("dR_curv_hvp", "std"),
           grad_dot_dR=("grad_dot_dR", "mean"), norm_grad_V_R=("norm_grad_V_R", "mean")))
emit("Value rank and distortion (clean final model)", g.agg(
    V_R=("V_R", "mean"), V_D=("V_D", "mean"), gap=("gap", "mean"), gap_std=("gap", "std"),
    gap_true=("gap_true", "first"), gap_err=("gap_err_vs_true", "mean"), n_correct_rank=("correct_rank", "sum"),
    V_D_err=("V_D_err", "mean"), det_max_err=("det_max_abs_err", "mean")))
emit("Actor (beta=3, clip 100): P(R), greedy, expected arrival time", g.agg(
    P_R=("actor_P_R", "mean"), P_R_min=("actor_P_R", "min"), P_R_max=("actor_P_R", "max"),
n_greedy_R=("greedy", lambda x: int((x == "R").sum())),
    T_stoch=("T_expected_stochastic", "mean"), T_opt=("T_optimal", "first"), any_clipped=("actor_clipped", "any")))
E["P_err"] = (E.actor_P_R - E.actor_P_R_theory).abs()
emit("Actor P(R) vs normalised clipped-weight theory", E.groupby("cond").P_err.max().to_frame("max_abs_err"))

# paired: bidir vs each baseline
rows = []
for cond in CONDS:
    pv = E[E.cond == cond].pivot(index="seed", columns="method",
                                 values=["dirsharp_max", "dR_curv_hvp", "det_max_abs_err", "gap", "actor_P_R",
                                         "T_expected_stochastic"])
    for mtr in ("dirsharp_max", "dR_curv_hvp", "det_max_abs_err", "gap", "actor_P_R", "T_expected_stochastic"):
        for base in ("adam", "sam", "up"):
            diff = pv[(mtr, "bidir")] - pv[(mtr, base)]
            rows.append(dict(cond=cond, metric=mtr, comparison=f"bidir_vs_{base}", bidir=pv[(mtr, "bidir")].mean(),
                             base=pv[(mtr, base)].mean(), diff_mean=diff.mean(), diff_min=diff.min(),
                             diff_max=diff.max(), n_bidir_lower=int((diff < 0).sum())))
emit("Bidirectional vs baselines, paired by seed", pd.DataFrame(rows).set_index(["cond", "metric", "comparison"]))
emit("Position chosen by the 3-point max (fraction of all 20k steps) and ties", C.set_index(["cond", "seed"]))
emit("Reuse check of baseline checkpoints: |gap(reloaded) - gap(value_runs.csv)|",
     E[E.method != "bidir"].groupby("cond").reuse_check_abs_err.max().to_frame("max"))
ch = G.groupby(["cond", G.step <= 200]).agg(frac_plus=("a_star", lambda x: (x > 0).mean()),
                                            mean_dV_R=("dV_R", "mean"), mean_dgap=("dgap", "mean"))
emit("Logged steps (early = step <= 200): chosen side and value change at the chosen position", ch)

with open(os.path.join(d, "summary_tables.md"), "w") as fh:
    fh.write("\n".join(out))

# ---------------------------------------------------------------- figure
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"adam": "#f47230", "sam": "#00b894", "up": "#f2a600", "bidir": "#6a4ce2"}
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})
LAB = {"adam": "Expectile\nAdam", "sam": "Expectile\nSAM", "up": "Expectile\nUpward",
       "bidir": "Expectile\nbidirectional\n3-point"}
TITLES = {"main_p033_L10": "Main: p=0.33, L_fail=10 (true gap −1.36, D better)",
          "fav_p080_L10": "Check: p=0.80, L_fail=10 (true gap +2.40, R better)"}
panels = [("dirsharp_max", "max{L(θ−ρd_R), L(θ), L(θ+ρd_R)} − L(θ)\n(ρ_eval=0.05, log)", True),
          ("dR_curv_hvp", "d_Rᵀ H d_R (HVP, log)", True),
          ("gap", "clean value gap V(R,G) − V(D,G)", False),
          ("actor_P_R", "actor P(teleport R | S, G)", False)]
fig, axes = plt.subplots(2, 4, figsize=(17, 8.6))
for i, cond in enumerate(CONDS):
    e = E[E.cond == cond]
    for j, (col, ylab, logy) in enumerate(panels):
        ax = axes[i, j]
        ax.grid(True, axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for x, mth in enumerate(ORDER):
            v = e[e.method == mth][col].values
            jit = np.linspace(-0.12, 0.12, len(v))
            ax.scatter(x + jit, v, s=16, color=COL[mth], alpha=0.55, lw=0, zorder=3)
            ax.errorbar([x + 0.25], [v.mean()], yerr=[v.std(ddof=1)], fmt="o", ms=7, color=COL[mth], mec="white",
                        mew=1, capsize=3, zorder=4)
        if logy:
            ax.set_yscale("log")
        if col == "gap":
            ax.axhline(0, color=TEXT, lw=1.1)
            gt = e.gap_true.iloc[0]
            ax.axhline(gt, color=TEXT2, lw=2, label=f"true gap {gt:+.2f}")
            for x, mth in enumerate(ORDER):
                n = int(e[e.method == mth].correct_rank.sum())
                ax.annotate(f"{n}/5", (x + 0.25, e[e.method == mth].gap.mean()), xytext=(7, 0),
                            textcoords="offset points", fontsize=8, color=TEXT2, va="center")
            ax.legend(fontsize=8, frameon=False, loc="best")
        if col == "actor_P_R":
            ax.axhline(0.5, color=TEXT, lw=1.1)
            ax.set_ylim(-0.03, 1.03)
            for x, mth in enumerate(ORDER):
                ee = e[e.method == mth]
                ax.annotate(f"T={ee.T_expected_stochastic.mean():.2f}", (x + 0.25, ee.actor_P_R.mean()),
                            xytext=(7, 0), textcoords="offset points", fontsize=7.5, color=TEXT2, va="center")
        ax.set_xticks(range(len(ORDER)), [LAB[m] for m in ORDER], fontsize=8)
        ax.set_ylabel(ylab, fontsize=8.5)
        if j == 0:
            ax.set_title(TITLES[cond], loc="left", fontsize=10.5, color=TEXT)
fig.suptitle("Bidirectional 3-point perturbation (max of L_B at θ + a·d_R, a ∈ {−ρ, 0, +ρ}, ρ=0.05) vs Adam / SAM / "
             "Upward — clean final models, 5 seeds; T = expected arrival steps of the stochastic actor",
             x=0.01, ha="left", fontsize=11, color=TEXT)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(d, "bidir_summary.png"), dpi=150)
print("wrote", os.path.join(d, "bidir_summary.png"))
