"""Tables and summary figures from the evaluation CSVs at one checkpoint step.

Usage (from ogbench_hiql/): python report_tables.py STEP OUT_DIR     e.g. python report_tables.py 1000000 results/summary
"""
import glob, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
STEP = int(sys.argv[1]); OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SRC = {  # env -> [(label, result dir, mode)]
    "pointmaze": [("HIQL", "pointmaze_rho0.05", "none")] + [
        (f"{n} ρ{r}", d, m) for r, d in (("0.05", "pointmaze_rho0.05"), ("0.2", "pointmaze_rho0.2"), ("1.0", "pointmaze_rho1.0"))
        for n, m in (("+SAM", "sam"), ("+Upward", "up"), ("+Proj.Up", "pup"))],
    "antmaze": [("HIQL", "antmaze_rho0.05", "none"), ("+SAM ρ0.05", "antmaze_rho0.05", "sam"),
                ("+Upward ρ0.05", "antmaze_rho0.05", "up"), ("+Proj.Up ρ0.05", "antmaze_rho0.05", "pup")]}
def evdir(d): return f"{R}/{d}/eval_step{STEP}"
def load(kind, d, mode):
    fs = sorted(glob.glob(f"{evdir(d)}/{kind}_{mode}_seed*_step{STEP}.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None
md = [f"# OGBench teleport results, checkpoint step {STEP}\n",
      "50 episodes x 5 tasks per seed; numbers = mean over seeds (sd over seeds in parentheses where given).\n"]
for env, rows in SRC.items():
    tab, outc, task_rows, cand = [], [], [], []
    for lab, d, mode in rows:
        E = load("episodes", d, mode)
        if E is None: continue
        ns = E.seed.nunique()
        E["approach_no_tp"] = E.approached_entrance & ~E.teleported
        ps = E.groupby("seed").agg(success=("success", "mean"), teleport=("teleported", "mean"),
                                   approach=("approached_entrance", "mean"), approach_no_tp=("approach_no_tp", "mean"),
                                   detour=("detour_progress", "mean"))
        succ_tp = (E.outcome == "success_via_teleport").mean(); succ_ntp = (E.outcome == "success_no_teleport").mean()
        tab.append(dict(method=lab, n_seeds=ns, success=f"{ps.success.mean():.3f} ({ps.success.std():.3f})",
                        success_via_tp=round(succ_tp, 3), success_no_tp=round(succ_ntp, 3),
                        teleport=round(ps.teleport.mean(), 3), approach=round(ps.approach.mean(), 3),
                        approach_but_no_tp=round(ps.approach_no_tp.mean(), 3), detour_progress=round(ps.detour.mean(), 3),
                        per_seed_success=" / ".join(f"{v:.3f}" for v in ps.success)))
        oc = E.outcome.value_counts(normalize=True).rename(lab); outc.append(oc)
        t = E.groupby("task").agg(success=("success", "mean"), teleport=("teleported", "mean"),
                                  detour=("detour_progress", "mean")).assign(method=lab)
        task_rows.append(t.reset_index())
        C = load("candidates", d, mode)
        if C is not None:
            cand.append(dict(method=lab, V_s0=C.V_s0.mean(), V_R=C.V_R.mean(), V_D=C.V_D.mean(),
                             gap_R_minus_D=C.gap_R_minus_D.mean(), frac_R_gt_D=(C.gap_R_minus_D > 0).mean(),
                             awr_w_R=C.awr_w_R.mean(), awr_w_D=C.awr_w_D.mean()))
    T = pd.DataFrame(tab).set_index("method"); O = pd.concat(outc, axis=1).T.fillna(0).round(3)
    K = pd.concat(task_rows); Cd = pd.DataFrame(cand).set_index("method").round(3)
    T.to_csv(f"{OUT}/{env}_step{STEP}_rollouts.csv"); O.to_csv(f"{OUT}/{env}_step{STEP}_outcomes.csv")
    K.to_csv(f"{OUT}/{env}_step{STEP}_per_task.csv", index=False); Cd.to_csv(f"{OUT}/{env}_step{STEP}_candidates.csv")
    md += [f"\n## {env}\n\n### Rollouts (pooled over 5 tasks)\n\n", T.to_markdown(), "\n\n### Outcome breakdown (fraction of episodes)\n\n",
           O.to_markdown(), "\n\n### Candidate values at task start (teleport-side w_R vs detour-side w_D)\n\n", Cd.to_markdown(),
           "\n\n### Success per task\n\n", K.pivot(index="method", columns="task", values="success").loc[T.index].round(3).to_markdown(),
           "\n\n### Teleport rate per task\n\n", K.pivot(index="method", columns="task", values="teleport").loc[T.index].round(3).to_markdown(), "\n"]
    # figure
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    labs = list(T.index); x = np.arange(len(labs))
    cols = ["#f47230", "#00b894", "#f2a600", "#257de0", "#007a5e", "#b87d00", "#1b5aa5", "#004d3b", "#7a5300", "#0f3566"][:len(labs)]
    sval = [float(s.split()[0]) for s in T.success]; ssd = [float(s.split("(")[1][:-1]) for s in T.success]
    ax[0].bar(x, sval, yerr=ssd, color=cols, capsize=3); ax[0].set_title("success rate (mean, sd over seeds)", loc="left")
    w = 0.38
    ax[1].bar(x - w/2, T.teleport, w, color="#555", label="teleported"); ax[1].bar(x + w/2, T.approach_but_no_tp, w, color="#bbb", label="approached entrance, no teleport")
    ax[1].legend(frameon=False, fontsize=8); ax[1].set_title("teleport vs hesitation at entrance", loc="left")
    oc_cols = [c for c in ["success_via_teleport", "success_no_teleport", "fail_trapped_isolated_exit", "fail_teleported_other",
                           "fail_no_teleport_detour_progress", "fail_no_teleport_stalled"] if c in O]
    cm = {"success_via_teleport": "#257de0", "success_no_teleport": "#00b894", "fail_trapped_isolated_exit": "#d63031",
          "fail_teleported_other": "#f2a600", "fail_no_teleport_detour_progress": "#a0a0a0", "fail_no_teleport_stalled": "#555"}
    bot = np.zeros(len(labs))
    for c in oc_cols:
        v = O.loc[labs, c].values; ax[2].bar(x, v, bottom=bot, color=cm[c], label=c); bot += v
    ax[2].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1, 1)); ax[2].set_title("outcome breakdown", loc="left")
    for a in ax:
        a.set_xticks(x, labs, rotation=30, ha="right", fontsize=8); a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{env}-teleport-navigate-v0, HIQL + value-update perturbation, checkpoint {STEP//1000}k "
                 f"(seeds: {', '.join(str(n) for n in T.n_seeds)})", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{OUT}/{env}_step{STEP}_summary.png", dpi=140); plt.close(fig)
open(f"{OUT}/ogbench_step{STEP}_tables.md", "w").write("".join(md))
print("".join(md))
