"""Toy comparison: SAM / Upward / Projected Upward at the same rho and seeds (CPU).

Toy task 1: main_p033_L10 (detour better, also in expected arrival time).
Toy task 2: fav_p080_L10  (teleport better in expected arrival time; we check whether detour choices increase).
rho = 0.05 is the primary comparison (existing checkpoints, reused); rho = 0.2 is the extra radius fixed before running
and applied identically to the three methods (sam/up reused from results/gap_direction, pup trained here).
Adam (no perturbation) is the reference for "did detour choices increase" and the arrival-time change.

Usage: python compare_rho.py --out results/rho_compare
"""
from __future__ import annotations

import argparse
import os

HERE = os.path.dirname(os.path.abspath(__file__))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from experiment import default_config  # noqa: E402
from gapdir import N_PER_ROUTE, SEEDS, V_all, ValueNet, train_actor  # noqa: E402
from gapdir_mdp import CONDITIONS, TeleportMDP  # noqa: E402

ROOT = HERE
CONDS = ["main_p033_L10", "fav_p080_L10"]
RHOS = [0.05, 0.2]


def ckpt(cond, method, rho, seed, toy_dir):
    if method == "adam":
        return f"{ROOT}/results/gap_direction/main/checkpoints/{cond}_adam_rho0.0_seed{seed}.pt"
    if method in ("sam", "up"):
        return f"{ROOT}/results/gap_direction/main/checkpoints/{cond}_{method}_rho{rho}_seed{seed}.pt"
    if rho == 0.05:
        return f"{ROOT}/results/projected_upward/main/checkpoints/{cond}_pup_rho0.05_seed{seed}.pt"
    return f"{toy_dir}/checkpoints/{cond}_pup_rho{rho}_seed{seed}.pt"


def evaluate(cond, method, rho, seed, toy_dir):
    cfg = default_config()
    m = TeleportMDP(*CONDITIONS[cond])
    net = ValueNet(m.n, cfg["hidden"], cfg["depth"])
    net.load_state_dict(torch.load(ckpt(cond, method, rho, seed, toy_dir)))
    V = V_all(net.double(), m)
    Vt = m.expectile_fixed_point(0.5)
    det = list(m.deterministic)
    err = V[det] - Vt[det]
    act = train_actor(V[m.S], V[m.D], V[m.R], "awr")
    T_R = m.arrival_time("R")
    P = act["P_R"]
    greedy = "R" if P > 0.5 else "D"
    row = dict(cond=cond, method=method, rho=rho if method != "adam" else 0.0, seed=seed, V_R=V[m.R], V_D=V[m.D],
               gap=V[m.R] - V[m.D], gap_true=Vt[m.R] - Vt[m.D], correct_rank=bool(np.sign(V[m.R] - V[m.D]) ==
                                                                                np.sign(Vt[m.R] - Vt[m.D])),
               det_max_abs_err=float(np.abs(err).max()), det_mean_abs_err=float(np.abs(err).mean()),
               actor_P_R=P, actor_P_D=1 - P, greedy=greedy, greedy_path="S->R->(G | fail chain)" if greedy == "R"
               else "S->D->d1..d4->G", T_expected_stochastic=P * T_R + (1 - P) * 6.0,
               T_greedy=T_R if greedy == "R" else 6.0, T_optimal=min(T_R, 6.0), T_R=T_R)
    row.update({f"err_{m.names[s]}": float(e) for s, e in zip(det, err)})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{ROOT}/results/rho_compare")
    a = ap.parse_args()
    rows = []
    for cond in CONDS:
        for s in SEEDS:
            rows.append(evaluate(cond, "adam", 0.0, s, a.out))
            for rho in RHOS:
                for mth in ("sam", "up", "pup"):
                    rows.append(evaluate(cond, mth, rho, s, a.out))
    E = pd.DataFrame(rows)
    ref = E[E.method == "adam"].set_index(["cond", "seed"])
    E["dP_D_vs_adam"] = [r.actor_P_D - ref.loc[(r.cond, r.seed), "actor_P_D"] for r in E.itertuples()]
    E["dT_stoch_vs_adam"] = [r.T_expected_stochastic - ref.loc[(r.cond, r.seed), "T_expected_stochastic"]
                             for r in E.itertuples()]
    E["dT_stoch_vs_optimal"] = E.T_expected_stochastic - E.T_optimal
    E.to_csv(os.path.join(a.out, "toy_eval_runs.csv"), index=False)
    g = E.groupby(["cond", "rho", "method"], sort=False)
    S = g.agg(gap=("gap", "mean"), gap_true=("gap_true", "first"), n_correct=("correct_rank", "sum"),
              det_max_err=("det_max_abs_err", "mean"), P_R=("actor_P_R", "mean"), P_R_min=("actor_P_R", "min"),
              P_R_max=("actor_P_R", "max"), n_greedy_D=("greedy", lambda x: int((x == "D").sum())),
              T_stoch=("T_expected_stochastic", "mean"), T_opt=("T_optimal", "first"),
              dP_D_vs_adam=("dP_D_vs_adam", "mean"), dT_vs_adam=("dT_stoch_vs_adam", "mean"),
              dT_vs_opt=("dT_stoch_vs_optimal", "mean"))
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.4g}".format):
        txt = S.to_string()
    print(txt)
    with open(os.path.join(a.out, "toy_summary.md"), "w") as f:
        f.write("### Toy: SAM / Upward / Projected Upward vs Adam (5 seeds, clean final models)\n\n```\n" + txt + "\n```\n")

    # figure
    COL = {"adam": "#f47230", "sam": "#00b894", "up": "#f2a600", "pup": "#257de0"}
    LAB = {"adam": "Adam", "sam": "SAM", "up": "Upward", "pup": "Proj. Upward"}
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))
    keys = [("adam", 0.0)] + [(m, r) for r in RHOS for m in ("sam", "up", "pup")]
    for i, cond in enumerate(CONDS):
        e = E[E.cond == cond]
        for j, (col, ylab, logy) in enumerate([("gap", "value gap V(R,G) − V(D,G)", False),
                                               ("det_max_abs_err", "deterministic-path max |V − V_true| (log)", True),
                                               ("T_expected_stochastic", "expected arrival time of the actor", False)]):
            ax = axes[i, j]
            ax.grid(True, axis="y", color="#e6e6e6")
            for x, (mth, rho) in enumerate(keys):
                v = e[(e.method == mth) & (e.rho == rho)][col].values
                ax.scatter(x + np.linspace(-0.12, 0.12, len(v)), v, s=14, color=COL[mth], alpha=0.6, lw=0)
                ax.errorbar([x + 0.25], [v.mean()], yerr=[v.std(ddof=1)], fmt="o", color=COL[mth], mec="white",
                            capsize=3)
            if logy:
                ax.set_yscale("log")
            if col == "gap":
                ax.axhline(0, color="k", lw=1)
                ax.axhline(e.gap_true.iloc[0], color="#666", ls="--", lw=1.5, label=f"true {e.gap_true.iloc[0]:+.2f}")
                ax.legend(frameon=False, fontsize=8)
            if col == "T_expected_stochastic":
                ax.axhline(e.T_optimal.iloc[0], color="#666", ls="--", lw=1.5, label="optimal")
                ax.legend(frameon=False, fontsize=8)
            ax.axvline(0.6, color="#bbb", lw=0.8)
            ax.axvline(3.6, color="#bbb", lw=0.8)
            ax.set_xticks(range(len(keys)), [f"{LAB[m]}\nρ={r}" if m != "adam" else "Adam" for m, r in keys],
                          fontsize=7.5)
            ax.set_ylabel(ylab, fontsize=8.5)
        axes[i, 0].set_title({"main_p033_L10": "Toy 1: p=0.33, L_fail=10 (detour better, true gap −1.36)",
                              "fav_p080_L10": "Toy 2: p=0.80, L_fail=10 (teleport better on average, true gap +2.40)"}[cond],
                             loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "toy_summary.png"), dpi=140)


if __name__ == "__main__":
    main()
