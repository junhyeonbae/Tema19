"""Tables for the directional-perturbation follow-up -> <dir>/summary_tables.md"""
import os
import sys

import numpy as np
import pandas as pd

import mdp

d = sys.argv[1] if len(sys.argv) > 1 else "results/directional/main"
runs = pd.read_csv(os.path.join(d, "runs.csv"))
diag = pd.read_csv(os.path.join(d, "perturbation_diag.csv"))
sc = pd.read_csv(os.path.join(d, "scalar_check.csv"))
out = []


def emit(title, t):
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 500,
                           "display.float_format", "{:.4f}".format):
        s = f"### {title}\n\n```\n{t.to_string()}\n```\n"
    print(s)
    out.append(s)


runs["rho"] = runs["rho"].fillna(0.0)
# distortion of the whole value function vs the tau=0.7 analytic fixed point (non-goal states)
names = mdp.STATE_NAMES[:-1]
for p in runs.p.unique():
    Vs = mdp.expectile_fixed_point(p, 0.7)
    m = runs.p == p
    runs.loc[m, "max_abs_err_vs_fixed_point"] = np.abs(
        runs.loc[m, [f"V_{n}" for n in names]].values - Vs[:-1]).max(1)
    runs.loc[m, "V_R_minus_fp"] = runs.loc[m, "V_R"] - Vs[mdp.R]
    runs.loc[m, "V_D_minus_fp"] = runs.loc[m, "V_D"] - Vs[mdp.D]
adam = runs[runs.method == "adam"].set_index(["p", "seed"])["gap"]
runs["gap_adam_same_seed"] = [adam.loc[(p, s)] for p, s in zip(runs.p, runs.seed)]
runs["gap_below_adam"] = runs.gap < runs.gap_adam_same_seed

order = {"adam": 0, "sam": 1, "up": 2, "down": 3}
runs["mo"] = runs.method.map(order)
G = runs.sort_values(["p", "mo", "rho"]).groupby(["p", "mo", "method", "rho"], sort=False)
main = G.agg(gap_mean=("gap", "mean"), gap_std=("gap", "std"), gap_min=("gap", "min"), gap_max=("gap", "max"),
             n_gap_below_adam=("gap_below_adam", "sum"), n_shortcut=("chooses_shortcut", "sum"),
             n_seeds=("seed", "count"), V_R=("V_R", "mean"), V_D=("V_D", "mean"),
             V_R_minus_fp=("V_R_minus_fp", "mean"), V_D_minus_fp=("V_D_minus_fp", "mean"),
             max_abs_err=("max_abs_err_vs_fixed_point", "mean"),
             expected_arrival_time=("expected_arrival_time", "mean")).droplevel("mo")
emit("Clean (perturbation removed) model: value gap and route, per (p, method, rho), 5 seeds", main)

# p=0.45: gap reduction vs switch to detour; p=0.80 at same rho: shortcut kept?
rows = []
for m in ("sam", "up", "down"):
    for rho in sorted(runs[(runs.method == m) & (runs.p == 0.45)].rho.unique()):
        a = runs[(runs.method == m) & (runs.rho == rho) & (runs.p == 0.45)]
        b = runs[(runs.method == m) & (runs.rho == rho) & (runs.p == 0.80)]
        rows.append(dict(method=m, rho=rho,
                         p045_gap_mean=a.gap.mean(), p045_gap_minus_adam=(a.gap - a.gap_adam_same_seed).mean(),
                         p045_n_gap_reduced=int(a.gap_below_adam.sum()),
                         p045_n_switched_to_detour=int((~a.chooses_shortcut).sum()),
                         p080_gap_mean=b.gap.mean() if len(b) else np.nan,
                         p080_n_shortcut_kept=int(b.chooses_shortcut.sum()) if len(b) else np.nan,
                         both_correct_seeds=int(sum((~a.set_index("seed").chooses_shortcut)
                                                    & b.set_index("seed").chooses_shortcut)) if len(b) else np.nan))
emit("p=0.45 gap reduction vs detour switch, and p=0.80 shortcut retention at the same rho (counts out of 5)",
     pd.DataFrame(rows).set_index(["method", "rho"]))

# First-order check of the perturbation itself (theta -> theta + eps), early training and all logged steps.
diag["early"] = diag.step <= 200
for col in ("dV_R", "dV_D", "dgap"):
    diag[f"abs_err_{col}"] = (diag[col] - diag[f"pred_{col}"]).abs()
fo = diag.groupby(["p", "method", "rho"]).agg(
    mean_dV_R=("dV_R", "mean"), mean_dV_D=("dV_D", "mean"), mean_dgap=("dgap", "mean"),
    mean_pred_dgap=("pred_dgap", "mean"),
    mae_dV_R=("abs_err_dV_R", "mean"), mae_dgap=("abs_err_dgap", "mean"),
    frac_dV_R_pos=("dV_R", lambda x: (x > 0).mean()), mean_norm_gR=("norm_gR", "mean"),
    mean_cos_gR_gD=("cos_gR_gD", "mean"))
emit("Perturbation probe at logged steps (theta -> theta+eps): measured vs first-order g.eps", fo)

e = diag[diag.early & (diag.p == 0.45) & (diag.rho == 0.05)].groupby("method").agg(
    mean_dV_R=("dV_R", "mean"), mean_pred_dV_R=("pred_dV_R", "mean"), mean_dV_D=("dV_D", "mean"),
    mean_pred_dV_D=("pred_dV_D", "mean"), mean_dgap=("dgap", "mean"), mean_pred_dgap=("pred_dgap", "mean"),
    frac_dV_R_pos=("dV_R", lambda x: (x > 0).mean()), frac_dgap_pos=("dgap", lambda x: (x > 0).mean()))
emit("Early training (steps 0-200), p=0.45, rho=0.05: change of V(R), V(D), gap under the perturbation", e)

# Local (one time point) approximation at the final parameters: if theta+eps sits at the loss minimum, the clean
# model is shifted by about -dX relative to the expectile fixed point.
f = runs[runs.method != "adam"].copy()
f["approx_clean_gap"] = f.gap_expectile_fixed_point - f.final_dgap
f["approx_V_R_shift"] = -f.final_dV_R
f["perturbed_gap"] = f.gap + f.final_dgap
loc = f.groupby(["p", "method", "rho"]).agg(
    clean_gap=("gap", "mean"), approx_clean_gap=("approx_clean_gap", "mean"),
    perturbed_gap=("perturbed_gap", "mean"), final_dgap=("final_dgap", "mean"),
    final_pred_dgap=("final_pred_dgap", "mean"), V_R_minus_fp=("V_R_minus_fp", "mean"),
    approx_V_R_shift=("approx_V_R_shift", "mean"), final_norm_gR=("final_norm_gR", "mean"),
    final_cos_gR_gD=("final_cos_gR_gD", "mean"))
emit("Local approximation at the final parameters (one time point): clean gap ~ fixed-point gap - dgap(eps)", loc)

emit("Scalar sanity check (single v for R, fixed analytic targets, full-batch GD)",
     sc.set_index(["p", "rho", "method"]))

with open(os.path.join(d, "summary_tables.md"), "w") as fh:
    fh.write("\n".join(out))
print(f"wrote {d}/summary_tables.md")
