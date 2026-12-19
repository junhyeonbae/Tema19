"""Tables and figure for results/local_mean_td/main."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else "results/local_mean_td/main"
E = pd.read_csv(os.path.join(d, "eval_runs.csv"))
C = pd.read_csv(os.path.join(d, "bidir_choice_stats.csv"))
CONDS = ["main_p033_L10", "fav_p080_L10"]
MODELS = [("expectile", "adam"), ("expectile", "bidir"), ("local_mean", "adam"), ("local_mean", "bidir")]
E["model"] = E.objective + "+" + E.optimizer
E["mo"] = E.model.map({f"{o}+{p}": i for i, (o, p) in enumerate(MODELS)})
E["co"] = E.cond.map(CONDS.index)
out = []


def emit(title, t):
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.4g}".format):
        s = f"### {title}\n\n```\n{t.to_string()}\n```\n"
    print(s)
    out.append(s)


g = E.sort_values(["co", "mo"]).groupby(["cond", "objective", "optimizer"], sort=False)
emit("Value, rank, distortion, actor (clean final models, 5 seeds)", g.agg(
    V_R=("V_R", "mean"), V_D=("V_D", "mean"), gap=("gap", "mean"), gap_std=("gap", "std"),
    gap_true=("gap_true", "first"), gap_abs_err=("gap_abs_err", "mean"), n_correct=("correct_rank", "sum"),
    V_D_err=("V_D_err", "mean"), det_max_err=("det_max_abs_err", "mean"), P_R=("actor_P_R", "mean"),
    n_greedy_R=("greedy", lambda x: int((x == "R").sum())), T_stoch=("T_expected_stochastic", "mean"),
    T_opt=("T_optimal", "first")))
E["P_err"] = (E.actor_P_R - E.actor_P_R_theory).abs()
emit("Actor P(R) vs theory from the actual clipped weights (max |diff|) and clipping",
     E.groupby(["cond", "model"]).agg(max_P_err=("P_err", "max"), any_clipped=("actor_clipped", "any")))
for tag, name in (("A", "A: all-expectile eval loss (tau=0.7 everywhere, all-expectile fixed-point target)"),
                  ("B", "B: mixed-tau eval loss (tau=0.5 at R, 0.7 elsewhere, mixed fixed-point target)")):
    emit(f"Directional sharpness on each model's d_R, rho_eval=0.05 — {name}", g.agg(
        L0=(f"{tag}_L0", "mean"), grad_norm=(f"{tag}_grad_norm", "mean"), dL_minus=(f"{tag}_dL_minus", "mean"),
        dL_plus=(f"{tag}_dL_plus", "mean"), dirsharp_max=(f"{tag}_dirsharp_max", "mean"),
        dirsharp_std=(f"{tag}_dirsharp_max", "std"), dR_curv=(f"{tag}_dR_curv_hvp", "mean"),
        dR_curv_std=(f"{tag}_dR_curv_hvp", "std")))

# paired: bidir vs adam within the same objective, same evaluation loss, same seed
rows = []
metrics = ["gap", "gap_abs_err", "det_max_abs_err", "V_D_err", "actor_P_R", "T_expected_stochastic",
           "A_dirsharp_max", "A_dR_curv_hvp", "A_L0", "A_grad_norm", "B_dirsharp_max", "B_dR_curv_hvp", "B_L0",
           "B_grad_norm"]
for cond in CONDS:
    for obj in ("expectile", "local_mean"):
        pv = E[(E.cond == cond) & (E.objective == obj)].pivot(index="seed", columns="optimizer", values=metrics)
        for mtr in metrics:
            diff = pv[(mtr, "bidir")] - pv[(mtr, "adam")]
            base = pv[(mtr, "adam")]
            rows.append(dict(cond=cond, objective=obj, metric=mtr, adam=base.mean(), bidir=pv[(mtr, "bidir")].mean(),
                             diff_mean=diff.mean(), diff_min=diff.min(), diff_max=diff.max(),
                             pct_mean=(100 * diff / base).mean() if (base.abs() > 1e-3).all() else np.nan,
                             n_bidir_lower=int((diff < 0).sum())))
        cr = E[(E.cond == cond) & (E.objective == obj)].pivot(index="seed", columns="optimizer", values="correct_rank")
        rows.append(dict(cond=cond, objective=obj, metric="n_correct_rank", adam=int(cr.adam.sum()),
                         bidir=int(cr.bidir.sum())))
emit("Bidirectional 3-point vs Adam within the same objective (paired by seed)",
     pd.DataFrame(rows).set_index(["cond", "objective", "metric"]))
emit("Bidirectional 3-point: chosen position fractions (local-mean objective)",
     C.set_index(["cond", "objective", "seed"])[["frac_minus", "frac_zero", "frac_plus", "n_exact_ties",
                                                 "n_zero_norm"]])
with open(os.path.join(d, "summary_tables.md"), "w") as fh:
    fh.write("\n".join(out))

# ---------------------------------------------------------------- figure
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"expectile+adam": "#f47230", "expectile+bidir": "#6a4ce2", "local_mean+adam": "#257de0",
       "local_mean+bidir": "#00b894"}
LAB = {"expectile+adam": "Expectile\n+ Adam", "expectile+bidir": "Expectile\n+ bidir 3-pt",
       "local_mean+adam": "R-local Mean\n+ Adam", "local_mean+bidir": "R-local Mean\n+ bidir 3-pt"}
TITLE = {"main_p033_L10": "Main: p=0.33, L_fail=10 (true gap −1.36 → D)",
         "fav_p080_L10": "Control: p=0.80, L_fail=10 (true gap +2.40 → R)"}
panels = [("gap", "clean value gap V(R,G) − V(D,G)", False),
          ("actor_P_R", "actor P(teleport R | S, G)", False),
          ("A_dirsharp_max", "eval loss A (all τ=0.7):\nmax ΔL on d_R, ρ_eval=0.05 (log)", True),
          ("B_dirsharp_max", "eval loss B (τ=0.5 at R):\nmax ΔL on d_R, ρ_eval=0.05 (log)", True)]
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})
keys = [f"{o}+{p}" for o, p in MODELS]
fig, axes = plt.subplots(2, 4, figsize=(17, 8.6))
for i, cond in enumerate(CONDS):
    e = E[E.cond == cond]
    for j, (col, ylab, logy) in enumerate(panels):
        ax = axes[i, j]
        ax.grid(True, axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for x, k in enumerate(keys):
            v = e[e.model == k][col].values
            ax.scatter(x + np.linspace(-0.12, 0.12, len(v)), v, s=16, color=COL[k], alpha=0.55, lw=0, zorder=3)
            ax.errorbar([x + 0.25], [v.mean()], yerr=[v.std(ddof=1)], fmt="o", ms=7, color=COL[k], mec="white",
                        mew=1, capsize=3, zorder=4)
        if logy:
            ax.set_yscale("log")
        if col == "gap":
            ax.axhline(0, color=TEXT, lw=1.1)
            gt = e.gap_true.iloc[0]
            ax.axhline(gt, color=TEXT2, lw=2, label=f"true gap {gt:+.2f}")
            for x, k in enumerate(keys):
                ee = e[e.model == k]
                ax.annotate(f"{int(ee.correct_rank.sum())}/5", (x + 0.25, ee.gap.mean()), xytext=(7, 0),
                            textcoords="offset points", fontsize=8, color=TEXT2, va="center")
            ax.legend(fontsize=8, frameon=False, loc="best")
        if col == "actor_P_R":
            ax.axhline(0.5, color=TEXT, lw=1.1)
            ax.set_ylim(-0.03, 1.03)
            for x, k in enumerate(keys):
                ee = e[e.model == k]
                ax.annotate(f"T={ee.T_expected_stochastic.mean():.2f}", (x + 0.25, ee.actor_P_R.mean()),
                            xytext=(7, 0), textcoords="offset points", fontsize=7.5, color=TEXT2, va="center")
        ax.set_xticks(range(4), [LAB[k] for k in keys], fontsize=7.8)
        ax.set_ylabel(ylab, fontsize=8.5)
        if j == 0:
            ax.set_title(TITLE[cond], loc="left", fontsize=10.5, color=TEXT)
fig.suptitle("R-local Mean TD (τ=0.5 only for transitions from R) vs all-expectile, each with Adam or bidirectional "
             "3-point perturbation (ρ=0.05). Clean final models, 5 seeds. Sharpness compared only within one "
             "evaluation loss.", x=0.01, ha="left", fontsize=10.5, color=TEXT)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(d, "local_mean_summary.png"), dpi=150)
print("wrote", os.path.join(d, "local_mean_summary.png"))
