"""Tables and figures for results/gap_direction/main."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gapdir_mdp import CONDITIONS, TeleportMDP

d = sys.argv[1] if len(sys.argv) > 1 else "results/gap_direction/main"
V = pd.read_csv(os.path.join(d, "value_runs.csv"))
A = pd.read_csv(os.path.join(d, "actor_runs.csv"))
D = pd.read_csv(os.path.join(d, "perturbation_diag.csv"))
F = pd.read_csv(os.path.join(d, "flatness_main.csv")) if os.path.exists(os.path.join(d, "flatness_main.csv")) else None
out = []
ORDER = ["mean", "adam", "sam", "up", "gap"]
CORD = list(CONDITIONS)


def emit(title, t):
    with pd.option_context("display.width", 260, "display.max_columns", 40, "display.max_rows", 300,
                           "display.float_format", "{:.4g}".format):
        s = f"### {title}\n\n```\n{t.to_string()}\n```\n"
    print(s)
    out.append(s)


V["mo"] = V.method.map(ORDER.index)
V["co"] = V.cond.map(CORD.index)
g = V.sort_values(["co", "mo", "rho"]).groupby(["cond", "method", "rho"], sort=False)
emit("Value (clean model): gap, rank, distortion — mean over 5 seeds", g.agg(
    gap=("gap", "mean"), gap_std=("gap", "std"), gap_true=("gap_true", "first"),
    gap_exp_fp=("gap_expectile_fp", "first"), gap_err=("gap_err_vs_true", "mean"),
    n_correct_rank=("correct_rank", "sum"), V_D_err=("V_D_err", "mean"),
    det_max_err=("det_max_abs_err", "mean"), detour_chain_max_err=("detour_chain_max_abs_err", "mean"),
    fail_chain_max_err=("fail_chain_max_abs_err", "mean"), n_skipped=("n_skipped", "sum")))

# gap vs up distortion, paired by (cond, rho, seed)
pv = V[V.method.isin(["up", "gap"])].pivot_table(index=["cond", "rho", "seed"], columns="method",
                                                 values=["det_max_abs_err", "V_D_err", "gap"])
rows = []
for (cond, rho), sub in pv.groupby(level=[0, 1], sort=False):
    rows.append(dict(cond=cond, rho=rho,
                     det_max_err_up=sub[("det_max_abs_err", "up")].mean(),
                     det_max_err_gap=sub[("det_max_abs_err", "gap")].mean(),
                     n_gap_less_distorted=int((sub[("det_max_abs_err", "gap")] < sub[("det_max_abs_err", "up")]).sum()),
                     abs_V_D_err_up=sub[("V_D_err", "up")].abs().mean(),
                     abs_V_D_err_gap=sub[("V_D_err", "gap")].abs().mean()))
emit("Distortion of deterministic-path values: gap direction vs Upward (paired by seed)",
     pd.DataFrame(rows).set_index(["cond", "rho"]))

# perturbation probe: early steps of main condition, rho 0.05
e = D[(D.cond == "main_p033_L10") & (D.rho == 0.05) & (D.step <= 200)]
emit("Perturbation probe, main condition, rho=0.05, steps 0-200 (all seeds): theta -> theta+eps", e.groupby("method").agg(
    dV_R=("dV_R", "mean"), dV_D=("dV_D", "mean"), dgap=("dgap", "mean"), pred_dgap=("pred_dgap", "mean"),
    frac_dgap_pos=("dgap", lambda x: (x > 0).mean()), norm_gR=("norm_gR", "mean"),
    norm_gR_minus_gD=("norm_gR_minus_gD", "mean"), cos_gR_gD=("cos_gR_gD", "mean")))
emit("Perturbation probe, all logged steps, rho=0.05: fraction of steps with dgap > 0",
     D[D.rho == 0.05].groupby(["cond", "method"]).agg(mean_dgap=("dgap", "mean"),
                                                      frac_dgap_pos=("dgap", lambda x: (x > 0).mean())))

# actor
A["rho"] = A["rho"].fillna(-1)
AO = ORDER + ["bc", "oracle_trueV"]
A["mo"] = A.method.map(AO.index)
A["co"] = A.cond.map(CORD.index)
ga = A.sort_values(["co", "mo", "rho"]).groupby(["cond", "method", "rho"], sort=False)
emit("High-level actor (beta=3, clip 100): teleport probability and arrival time (rho=-1: not applicable)", ga.agg(
    value_gap=("value_gap", "mean"), P_R=("P_R", "mean"), P_R_min=("P_R", "min"), P_R_max=("P_R", "max"),
    n_greedy_R=("greedy", lambda x: int((x == "R").sum())), n_greedy_D=("greedy", lambda x: int((x == "D").sum())),
    n_tie=("greedy", lambda x: int((x == "tie").sum())), n_greedy_correct=("greedy_correct", "sum"),
    T_stoch=("T_expected_stochastic", "mean"), T_greedy=("T_expected_greedy", "mean"), T_opt=("T_optimal", "first"),
    max_abs_logodds_err=("logodds_err_vs_theory", lambda x: x.abs().max()), any_clipped=("clipped", "any")))

if F is not None:
    F["mo"] = F.method.map(ORDER.index)
    emit("Flatness, main condition (p=0.33, L_fail=10): common frozen tau=0.7 TD loss, by (method, rho_train)",
         F.sort_values(["mo", "rho"]).groupby(["method", "rho"], sort=False)[
             ["L0", "grad_norm", "lambda_max", "dgap_curv_hvp", "dR_curv_hvp"]].agg(["mean", "std"]).T)
    rows = []
    for rho in (0.05, 0.2):
        fp = F[(F.rho == rho) | (F.method == "adam")].pivot(index="seed", columns="method",
                                                             values=["lambda_max", "dgap_curv_hvp"])
        for mtr in ("lambda_max", "dgap_curv_hvp"):
            for base in ("adam", "sam", "up"):
                diff = fp[(mtr, "gap")] - fp[(mtr, base)]
                rows.append(dict(rho=rho, metric=mtr, comparison=f"gap_vs_{base}", gap_mean=fp[(mtr, "gap")].mean(),
                                 base_mean=fp[(mtr, base)].mean(), diff_mean=diff.mean(), diff_min=diff.min(),
                                 diff_max=diff.max(), pct_mean=(100 * diff / fp[(mtr, base)]).mean(),
                                 n_gap_larger=int((diff > 0).sum())))
    emit("Flatness, gap direction vs baselines at the same rho (paired by seed; adam has no rho)",
         pd.DataFrame(rows).set_index(["rho", "metric", "comparison"]))
    lz = F[[c for c in F.columns if c.startswith("lambda_max_")]].max()
    emit("Lanczos convergence (max over all flatness runs)", lz.to_frame("max"))

with open(os.path.join(d, "summary_tables.md"), "w") as fh:
    fh.write("\n".join(out))

# ---------------------------------------------------------------- figures
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"mean": "#257de0", "adam": "#f47230", "sam": "#00b894", "up": "#f2a600", "gap": "#ee7fac",
       "bc": "#999999", "oracle_trueV": "#191919"}
LAB = {"mean": "Mean TD\n(τ=0.5)", "adam": "Expectile\nAdam", "sam": "Expectile\nSAM", "up": "Expectile\nUpward",
       "gap": "Expectile\nGap dir.", "bc": "BC", "oracle_trueV": "true V\n(oracle)"}
TITLE = {"main_p033_L10": "Main: p=0.33, L_fail=10 (D better; expectile prefers R)",
         "ctrl_p033_L12": "Control: p=0.33, L_fail=12 (D better; both prefer D)",
         "fav_p080_L10": "Favourable: p=0.80, L_fail=10 (R better)"}
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})


def strip(ax, xs, vals_by_x, colors):
    for x, (vals, c) in enumerate(zip(vals_by_x, colors)):
        jit = np.linspace(-0.12, 0.12, len(vals))
        ax.scatter(x + jit, vals, s=16, color=c, alpha=0.55, lw=0, zorder=3)
        ax.errorbar([x + 0.25], [np.mean(vals)], yerr=[np.std(vals, ddof=1)] if len(vals) > 1 else None,
                    fmt="o", ms=7, color=c, mec="white", mew=1, capsize=3, zorder=4)


fig, axes = plt.subplots(3, 2, figsize=(14, 12), gridspec_kw=dict(width_ratios=[1, 1.25]))
for i, cond in enumerate(CORD):
    m = TeleportMDP(*CONDITIONS[cond])
    v = V[(V.cond == cond) & ((V.rho == 0.05) | V.method.isin(["mean", "adam"]))]
    ax = axes[i, 0]
    ax.grid(True, axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    gt, ge = v.gap_true.iloc[0], v.gap_expectile_fp.iloc[0]
    ax.axhline(0, color=TEXT, lw=1.1)
    ax.axhline(gt, color=TEXT2, lw=2, label=f"true gap {gt:+.2f}")
    ax.axhline(ge, color=TEXT2, lw=2, ls=(0, (4, 3)), label=f"τ=0.7 expectile fixed point {ge:+.3f}")
    strip(ax, ORDER, [v[v.method == mth].gap.values for mth in ORDER], [COL[mth] for mth in ORDER])
    for x, mth in enumerate(ORDER):
        n = int(v[v.method == mth].correct_rank.sum())
        ax.text(x, ax.get_ylim()[1] if False else None or 0, "", fontsize=1)
        ax.annotate(f"{n}/5 correct", (x + 0.25, v[v.method == mth].gap.mean()), xytext=(8, 0),
                    textcoords="offset points", fontsize=8, color=TEXT2, va="center")
    ax.set_xticks(range(len(ORDER)), [LAB[mth] for mth in ORDER])
    ax.set_ylabel("value gap V(R,G) − V(D,G)")
    ax.set_title(TITLE[cond] + "  —  value (ρ=0.05)", loc="left", fontsize=10, color=TEXT)
    ax.legend(loc="best", fontsize=8, frameon=False)

    bx = axes[i, 1]
    a = A[(A.cond == cond) & ((A.rho == 0.05) | A.method.isin(["mean", "adam", "bc", "oracle_trueV"]))]
    meths = ORDER + ["bc", "oracle_trueV"]
    bx.grid(True, axis="y", color=GRID, lw=0.8); bx.set_axisbelow(True)
    bx.axhline(0.5, color=TEXT, lw=1.1)
    strip(bx, meths, [a[a.method == mth].P_R.values for mth in meths], [COL[mth] for mth in meths])
    for x, mth in enumerate(meths):
        aa = a[a.method == mth]
        bx.annotate(f"T={aa.T_expected_stochastic.mean():.2f}", (x + 0.25, aa.P_R.mean()), xytext=(7, 0),
                    textcoords="offset points", fontsize=7.5, color=TEXT2, va="center")
    bx.set_ylim(-0.03, 1.03)
    bx.set_xticks(range(len(meths)), [LAB[mth] for mth in meths])
    bx.set_ylabel("actor P(teleport R | S, G)")
    better = "R" if m.arrival_time("R") < 6 else "D"
    bx.set_title(f"high-level actor (β=3): correct greedy choice = {better};  T_R={m.arrival_time('R'):.2f}, T_D=6",
                 loc="left", fontsize=10, color=TEXT)
fig.suptitle("Value gap (left) and high-level teleport probability (right), 5 seeds (dots) with mean ± std; "
             "T = expected arrival steps of the stochastic actor", x=0.01, ha="left", fontsize=11, color=TEXT)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(os.path.join(d, "gap_and_actor.png"), dpi=150)

# rho sweep figure
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, cond in zip(axes, CORD):
    v = V[V.cond == cond]
    ax.set_xscale("log")
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.axhline(0, color=TEXT, lw=1.1)
    ax.axhline(v.gap_true.iloc[0], color=TEXT2, lw=2, label="true gap")
    ax.axhline(v[v.method == "adam"].gap.mean(), color=COL["adam"], lw=2, ls=(0, (4, 3)), label="Expectile Adam")
    for mth, mk in (("sam", "D"), ("up", "^"), ("gap", "v")):
        s = v[v.method == mth].groupby("rho").agg(mu=("gap", "mean"), sd=("gap", "std"), n=("correct_rank", "sum"))
        ax.errorbar(s.index, s.mu, yerr=s.sd, color=COL[mth], marker=mk, ms=7, mec="white", lw=2, capsize=3,
                    label=LAB[mth].replace("\n", " "))
        for rho, r in s.iterrows():
            ax.annotate(f"{int(r.n)}/5", (rho, r.mu), xytext=(5, 4), textcoords="offset points", fontsize=7.5,
                        color=TEXT2)
    ax.set_xticks([0.01, 0.05, 0.2], ["0.01", "0.05", "0.2"])
    ax.set_xlabel("ρ (same for all perturbations and conditions)")
    ax.set_title(TITLE[cond], loc="left", fontsize=9.5, color=TEXT)
axes[0].set_ylabel("clean value gap"); axes[0].legend(fontsize=8, frameon=False)
fig.suptitle("ρ sweep: clean value gap (labels: seeds with the correct rank)", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(os.path.join(d, "rho_sweep.png"), dpi=150)
print("wrote figures and summary_tables.md")
