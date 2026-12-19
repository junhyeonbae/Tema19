"""Tables and figure for results/projected_upward/main."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else "results/projected_upward/main"
E = pd.read_csv(os.path.join(d, "eval_runs.csv"))
D = pd.read_csv(os.path.join(d, "perturbation_diag.csv"))
S = pd.read_csv(os.path.join(d, "train_stats.csv"))
has_m = os.path.exists(os.path.join(d, "eval_runs_matched.csv"))
if has_m:
    E = pd.concat([E, pd.read_csv(os.path.join(d, "eval_runs_matched.csv"))], ignore_index=True)
    D = pd.concat([D, pd.read_csv(os.path.join(d, "perturbation_diag_matched.csv"))], ignore_index=True)
    S = pd.concat([S, pd.read_csv(os.path.join(d, "train_stats_matched.csv"))], ignore_index=True)
CONDS = ["main_p033_L10", "fav_p080_L10"]
ORDER = ["adam", "sam", "gap", "up", "pup", "pos", "pupm"]
E["mo"] = E.method.map(ORDER.index)
E["co"] = E.cond.map(CONDS.index)
out = []


def emit(title, t):
    with pd.option_context("display.width", 260, "display.max_columns", 50, "display.float_format", "{:.4g}".format):
        s = f"### {title}\n\n```\n{t.to_string()}\n```\n"
    print(s)
    out.append(s)


# ---------------------------------------------------------------- perturbation diagnostics
emit("Training stats (skips, effective rank of J_det, one-sided choice, matched radius)", S.set_index(
    ["cond", "method", "seed"]))
D["phase"] = np.where(D.step <= 200, "early(<=200)", "late(>200)")
keys = ["norm_eps", "max_abs_Jdet_eps", "max_abs_Jdet_eps_rel", "pred_dV_R", "dV_R", "dV_D", "dgap",
        "max_abs_dV_det"]
rows = []
for (cond, mth, ph), g in D.groupby(["cond", "method", "phase"]):
    for tag in ("up", "proj"):
        r = dict(cond=cond, run=mth, phase=ph, direction=tag, n=len(g),
                 u_over_gR=g.u_over_gR.mean(), rank=g["rank"].mean())
        r.update({k: g[f"{tag}_{k}"].mean() for k in keys})
        r["max_over_steps_max_abs_dV_det"] = g[f"{tag}_max_abs_dV_det"].max()
        r["max_over_steps_Jdet_eps"] = g[f"{tag}_max_abs_Jdet_eps"].max()
        r["dV_R_pred_rel_err"] = ((g[f"{tag}_dV_R"] - g[f"{tag}_pred_dV_R"]).abs() / g[f"{tag}_pred_dV_R"].abs()).mean()
        rows.append(r)
emit("Same-theta perturbation probe: both directions evaluated at the CURRENT theta of each run "
     "(rows 'up'/'proj' = Upward eps / projected eps, rho=0.05 unless run=pupm). Mean over logged steps and seeds",
     pd.DataFrame(rows).set_index(["cond", "run", "phase", "direction"]))
det_cols = sorted([c for c in D if c.startswith("proj_dV_") and c[8:] not in ("R", "D", "S")
                   or c == "proj_dV_D"])
for cond in CONDS:
    g = D[(D.cond == cond) & (D.method.isin(["up", "pup"]))]
    t = pd.DataFrame({tag: g[[c.replace("proj_", f"{tag}_") for c in det_cols]].abs().mean().values
                      for tag in ("up", "proj")}, index=[c[8:] for c in det_cols])
    emit(f"{cond}: mean |dV(s,G)| per preserved state right after the perturbation (up and pup runs, all steps)", t)

# ---------------------------------------------------------------- final values / actor
g = E.sort_values(["co", "mo"]).groupby(["cond", "method"], sort=False)
emit("Clean final models (5 seeds): value, rank, distortion, actor", g.agg(
    V_R=("V_R", "mean"), V_D=("V_D", "mean"), gap=("gap", "mean"), gap_std=("gap", "std"),
    gap_true=("gap_true", "first"), gap_abs_err=("gap_abs_err", "mean"), n_correct=("correct_rank", "sum"),
    V_D_err=("V_D_err", "mean"), det_max_err=("det_max_abs_err", "mean"), det_mean_err=("det_mean_abs_err", "mean"),
    P_R=("actor_P_R", "mean"), n_greedy_R=("greedy", lambda x: int((x == "R").sum())),
    T_stoch=("T_expected_stochastic", "mean"), T_opt=("T_optimal", "first")))
errc = [c for c in E if c.startswith("err_")]
emit("Per-state signed value error V - V_true on preserved states (mean over seeds)",
     E.sort_values(["co", "mo"]).groupby(["cond", "method"], sort=False)[errc].mean())
E["P_err"] = (E.actor_P_R - E.actor_P_R_theory).abs()
emit("Actor P(R) vs clipped-weight theory (max |diff|)", E.groupby(["cond", "method"]).P_err.max().to_frame())

rows = []
for cond in CONDS:
    pv = E[E.cond == cond].pivot(index="seed", columns="method", values=["gap", "gap_abs_err", "det_max_abs_err",
                                                                          "actor_P_R", "T_expected_stochastic"])
    for mth in [x for x in ("pup", "pos", "pupm") if (("gap", x) in pv)]:
        for mtr in ("gap", "gap_abs_err", "det_max_abs_err", "actor_P_R", "T_expected_stochastic"):
            diff = pv[(mtr, mth)] - pv[(mtr, "up")]
            rows.append(dict(cond=cond, comparison=f"{mth}_vs_up", metric=mtr, up=pv[(mtr, "up")].mean(),
                             other=pv[(mtr, mth)].mean(), diff_mean=diff.mean(), diff_min=diff.min(),
                             diff_max=diff.max(), n_other_lower=int((diff < 0).sum())))
emit("Paired by seed vs Upward (rho=0.05)", pd.DataFrame(rows).set_index(["cond", "comparison", "metric"]))

M = E[E.cond == "main_p033_L10"].sort_values("mo")
sh = ["L0", "grad_norm", "eval_u_over_gR", "dP_dL_minus", "dP_dL_plus", "dP_dirsharp3", "dP_curv_hvp", "dP_curv_fd",
      "dR_dirsharp3", "dR_curv_hvp"]
emit("Main: sharpness on the common held-out batch, analytic frozen tau=0.7 target, rho_eval=0.05; dP = each "
     "model's own projected direction, dR = its grad V(R) direction (mean, std over 5 seeds)",
     M.groupby("method", sort=False)[sh].agg(["mean", "std"]))
pv = M.pivot(index="seed", columns="method", values=["dP_dirsharp3", "dP_curv_hvp"])
rows = []
for a_, b_ in (("pos", "pup"), ("pos", "up"), ("pup", "up")):
    for mtr in ("dP_dirsharp3", "dP_curv_hvp"):
        diff = pv[(mtr, a_)] - pv[(mtr, b_)]
        rows.append(dict(comparison=f"{a_}_vs_{b_}", metric=mtr, diff_mean=diff.mean(),
                         pct=(100 * diff / pv[(mtr, b_)]).mean(), n_lower=int((diff < 0).sum())))
emit("Main sharpness, paired by seed", pd.DataFrame(rows).set_index(["comparison", "metric"]))
with open(os.path.join(d, "summary_tables.md"), "w") as fh:
    fh.write("\n".join(out))

# ---------------------------------------------------------------- figure
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"adam": "#f47230", "sam": "#00b894", "gap": "#aaaaaa", "up": "#f2a600", "pup": "#257de0", "pos": "#6a4ce2",
       "pupm": "#0a3d7a"}
LAB = {"adam": "Adam", "sam": "SAM", "gap": "Gap dir.", "up": "Upward", "pup": "Projected\nUpward",
       "pos": "Projected\none-sided", "pupm": "Projected\nmatched g·ε"}
TITLE = {"main_p033_L10": "Main p=0.33, L_fail=10 (true gap −1.36 → D)",
         "fav_p080_L10": "Control p=0.80, L_fail=10 (true gap +2.40 → R)"}
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(2, 4, figsize=(19, 8.8))
for i, cond in enumerate(CONDS):
    # (a) immediate effect of the applied perturbation, late phase
    ax = axes[i, 0]
    qs = ["dV_R", "dV_D", "dgap", "max_abs_dV_det"]
    runs = [("up", "up", "Upward"), ("pup", "proj", "Projected")]
    if has_m:
        runs.append(("pupm", "proj", "Proj. matched"))
    w = 0.8 / len(runs)
    for k, (run, tag, lab) in enumerate(runs):
        gg = D[(D.cond == cond) & (D.method == run) & (D.step > 200)]
        vals = [gg[f"{tag}_{q}"].mean() for q in qs]
        ax.bar(np.arange(4) + (k - (len(runs) - 1) / 2) * w, vals, w * 0.92, color=COL[run], label=lab)
    ax.axhline(0, color=TEXT, lw=0.9)
    ax.set_xticks(range(4), ["ΔV(R)", "ΔV(D)", "Δgap", "max|ΔV(S_det)|"], fontsize=8.5)
    ax.set_ylabel("change right after ε (steps > 200, 5 seeds)", fontsize=8.5)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title(TITLE[cond], loc="left", fontsize=10.5, color=TEXT)
    ax.grid(True, axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    e = E[E.cond == cond]
    ms = [x for x in ORDER if x in set(e.method)]
    panels = [("gap", "clean final gap V(R,G) − V(D,G)", False),
              ("det_max_abs_err", "deterministic-path max |V − V_true| (log)", True),
              ("dP_dirsharp3" if cond == "main_p033_L10" else "actor_P_R",
               "3-pt max ΔL on own projected dir., ρ_eval=0.05 (log)" if cond == "main_p033_L10"
               else "actor P(teleport R | S, G)", cond == "main_p033_L10")]
    for j, (col, ylab, logy) in enumerate(panels, start=1):
        ax = axes[i, j]
        ax.grid(True, axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for x, mth in enumerate(ms):
            v = e[e.method == mth][col].values
            ax.scatter(x + np.linspace(-0.12, 0.12, len(v)), v, s=16, color=COL[mth], alpha=0.55, lw=0, zorder=3)
            ax.errorbar([x + 0.25], [v.mean()], yerr=[v.std(ddof=1)], fmt="o", ms=7, color=COL[mth], mec="white",
                        mew=1, capsize=3, zorder=4)
        if logy:
            ax.set_yscale("log")
        if col == "gap":
            ax.axhline(0, color=TEXT, lw=1.1)
            gt = e.gap_true.iloc[0]
            ax.axhline(gt, color=TEXT2, lw=2, ls="--", label=f"true gap {gt:+.2f}")
            for x, mth in enumerate(ms):
                ee = e[e.method == mth]
                ax.annotate(f"{int(ee.correct_rank.sum())}/5", (x + 0.25, ee.gap.mean()), xytext=(7, 0),
                            textcoords="offset points", fontsize=8, color=TEXT2, va="center")
            ax.legend(fontsize=8, frameon=False, loc="best")
        if col == "actor_P_R":
            ax.axhline(0.5, color=TEXT, lw=1.1)
            ax.set_ylim(-0.03, 1.03)
        ax.set_xticks(range(len(ms)), [LAB[x] for x in ms], fontsize=7.8)
        ax.set_ylabel(ylab, fontsize=8.5)
fig.suptitle("Projected Upward: ε = ρ·u/‖u‖, u = g_R projected onto null(J_det), S_det = {D, d1–d4, f1–f8}; "
             "ρ=0.05, clean final models, 5 seeds (Adam/SAM/Gap/Upward reused)", x=0.01, ha="left", fontsize=11,
             color=TEXT)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(d, "projected_upward_summary.png"), dpi=150)
print("wrote", os.path.join(d, "projected_upward_summary.png"))
