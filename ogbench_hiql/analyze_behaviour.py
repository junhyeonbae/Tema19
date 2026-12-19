"""Behaviour analysis behind the report: paired seed differences, outcomes per task, re-entry after a teleport,
and whether the start-state value gap predicts the teleport rate.

Usage (from ogbench_hiql/): python analyze_behaviour.py STEP > results/summary/behaviour_stepSTEP.txt
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
STEP = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
MODES = [("HIQL", "none"), ("SAM", "sam"), ("Up", "up"), ("PUp", "pup")]
DIRS = {"pointmaze": ["pointmaze_rho0.05", "pointmaze_rho0.2", "pointmaze_rho1.0"], "antmaze": ["antmaze_rho0.05"]}


def load(kind, d, mode):
    fs = sorted(glob.glob(f"{R}/{d}/eval_step{STEP}/{kind}_{mode}_seed*_step{STEP}.csv"))
    assert len(fs) == 3, (d, mode, fs)
    return pd.concat([pd.read_csv(f) for f in fs])


trapped = ("outcome", lambda x: (x == "fail_trapped_isolated_exit").mean())
reentry = ("n_teleports", lambda x: (x > 1).mean())
for env, dirs in DIRS.items():
    rows = [(n, dirs[0], m) for n, m in MODES] + [(f"{n}@{d.split('rho')[1]}", d, m) for d in dirs[1:] for n, m in MODES[1:]]
    E = pd.concat([load("episodes", d, m).assign(M=n) for n, d, m in rows])
    C = pd.concat([load("candidates", d, m).assign(M=n) for n, d, m in rows])
    print(f"================ {env}, step {STEP}")
    p = E.groupby(["M", "seed"], sort=False).success.mean().unstack()
    print("\nsuccess minus HIQL, per seed\n", (p - p.loc["HIQL"]).assign(mean=lambda x: x.mean(axis=1)).round(3))
    print("\noutcome fractions per task\n", pd.crosstab([E.task, E.M], E.outcome, normalize="index").round(2))
    T = E[E.teleported]
    agg = dict(n=("success", "size"), teleports_per_ep=("n_teleports", "mean"), reentry=reentry, trapped=trapped,
               success=("success", "mean"))
    print("\nteleported episodes only, all tasks\n", T.groupby("M", sort=False).agg(**agg).round(3))
    print("\nteleported episodes only, tasks 3-4\n", T[T.task.isin([3, 4])].groupby("M", sort=False).agg(**agg).round(3))
    print("\ntask 2 success per seed\n", E[E.task == 2].groupby(["M", "seed"], sort=False).success.mean().unstack().round(2))
    J = C.groupby(["M", "seed", "task"]).gap_R_minus_D.max().reset_index().merge(
        E.groupby(["M", "seed", "task"]).teleported.mean().reset_index())
    r = spearmanr(J.gap_R_minus_D, J.teleported)
    print(f"\nSpearman(start-state value gap, teleport rate) = {r[0]:.3f} (p = {r[1]:.2f}, n = {len(J)})")
    print("V_s0 / gap / clip fraction\n", C.groupby("M", sort=False)[["V_s0", "gap_R_minus_D", "awr_w_R_clip_frac"]].mean().round(2))
