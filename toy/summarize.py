"""Aggregate results/main (and optional results/rho_sweep) into tables printed to stdout and summary_tables.md."""
import glob
import os
import sys

import numpy as np
import pandas as pd

import mdp

root = sys.argv[1] if len(sys.argv) > 1 else "results"
df = pd.read_csv(os.path.join(root, "main", "runs.csv"))
out = []


def emit(title, table):
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.4f}".format):
        s = f"### {title}\n\n```\n{table.to_string()}\n```\n"
    print(s)
    out.append(s)


g = df.groupby(["p", "method"])
emit("Value gap V(R,G) - V(D,G) (mean ± std over seeds)", g.agg(
    gap_mean=("gap", "mean"), gap_std=("gap", "std"), gap_min=("gap", "min"), gap_max=("gap", "max"),
    gap_fixed_point_own_tau=("gap_fixed_point_own_tau", "first"), gap_true=("gap_true", "first"),
    n_shortcut=("route", lambda r: int((r == "shortcut").sum())), n_seeds=("seed", "nunique"),
    correct_route_rate=("correct_route", "mean")))

emit("Learned V(R,G), V(D,G) and distance to own-tau analytic fixed point", g.agg(
    V_R=("V_R", "mean"), V_D=("V_D", "mean"), max_abs_err=("max_abs_err_vs_fixed_point", "mean")))

emit("Path choice consequences", g.agg(
    expected_arrival_time=("expected_arrival_time", "mean"),
    rollout_mean_arrival_time=("rollout_mean_arrival_time", "mean"),
    rollout_success_within_8=("rollout_success_within_8", "mean")))

# Sharpness: paired comparison per (p, seed), tau=0.7 methods only.
sharp_cols = sorted([c for c in df.columns if c.startswith("sharp_") and "std" not in c],
                    key=lambda c: (c.split("_rho")[0], float(c.split("_rho")[1])))
sh = df[df.method.isin(["expectileTD_adam", "expectileTD_sam"])]
emit("Value-loss sharpness on held-out batch, common frozen analytic tau=0.7 target (mean over seeds)",
     sh.groupby(["p", "method"])[["heldout_loss", "heldout_grad_norm"] + sharp_cols].mean().T)
piv = sh.pivot_table(index=["p", "seed"], columns="method", values=sharp_cols)
rows = []
for c in sharp_cols:
    for p in sorted(df.p.unique()):
        a = piv.loc[p][(c, "expectileTD_adam")]
        s = piv.loc[p][(c, "expectileTD_sam")]
        rows.append(dict(metric=c, p=p, adam=a.mean(), sam=s.mean(), sam_over_adam=(s / a).mean(),
                         seeds_sam_lower=int((s < a).sum())))
emit("Sharpness, SAM vs Adam paired by seed", pd.DataFrame(rows).set_index(["metric", "p"]))

# Per-state deviation from the tau=0.7 analytic fixed point.
names = mdp.STATE_NAMES[:-1]
dev = []
for (p, m), d in df[df.tau == 0.7].groupby(["p", "method"]):
    dev.append(dict(p=p, method=m, **{n: (d[f"V_{n}"] - d[f"Vstar_{n}"]).mean() for n in names}))
emit("Per-state mean deviation V - V*_0.7 (tau=0.7 methods)", pd.DataFrame(dev).set_index(["p", "method"]).T)

# Supplementary SAM rho sweep at p = 0.45.
sweep = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(root, "rho_sweep", "*", "runs.csv")))]
if sweep:
    base = df[(df.p == 0.45) & (df.method != "meanTD_adam")].copy()
    base["rho"] = base["rho"].fillna(0.0)
    sw = pd.concat([base] + sweep)
    sw["rho"] = sw["rho"].fillna(0.0)
    emit("Supplementary: p=0.45, SAM radius sweep (rho=0 is expectileTD_adam)", sw.groupby(["method", "rho"]).agg(
        gap_mean=("gap", "mean"), gap_std=("gap", "std"), gap_min=("gap", "min"),
        n_shortcut=("route", lambda r: int((r == "shortcut").sum())),
        V_R=("V_R", "mean"), V_D=("V_D", "mean"), max_abs_err=("max_abs_err_vs_fixed_point", "mean"),
        sharp_sam1_rho005=("sharp_sam1_rho0.05", "mean"), sharp_rand_rho1=("sharp_rand_mean_rho1.0", "mean")))

with open(os.path.join(root, "summary_tables.md"), "w") as f:
    f.write("\n".join(out))
print(f"wrote {root}/summary_tables.md")
