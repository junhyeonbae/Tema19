from __future__ import annotations

import argparse
import copy
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from experiment import default_config, expectile_td_loss
from gapdir import N_PER_ROUTE, SEEDS, ValueNet, V_all, fnorm, shift, train_actor, vgrad
from gapdir_mdp import CONDITIONS, TeleportMDP

RHO = 0.05
TAU = 0.7
CONDS = ["main_p033_L10", "fav_p080_L10"]
NORM_EPS = 1e-12
TIE_PRIORITY = (0.0, -1.0, 1.0)          # in units of rho
BASE_CK = "results/gap_direction/main/checkpoints"
RHO_EVAL = 0.05


def train_bidir(cond, seed, cfg, diag_steps):
    p, L = CONDITIONS[cond]
    m = TeleportMDP(p, L)
    data = m.make_dataset(N_PER_ROUTE, seed)
    rng = np.random.default_rng(10_000 * seed + 1)               # same as gapdir.train
    batch_idx = rng.integers(0, len(data["s"]), size=(cfg["steps"], cfg["batch_size"]))
    torch.manual_seed(seed)
    online = ValueNet(m.n, cfg["hidden"], cfg["depth"])
    target = copy.deepcopy(online)
    for q in target.parameters():
        q.requires_grad_(False)
    opt = torch.optim.Adam(online.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["steps"])
    ps = list(online.parameters())
    s = torch.as_tensor(data["s"]); r = torch.as_tensor(data["r"])
    s2 = torch.as_tensor(data["s_next"]); done = torch.as_tensor(data["done"])
    g = torch.full_like(s, m.G)
    counts = {-1.0: 0, 0.0: 0, 1.0: 0}
    n_tie, n_near_tie, n_zero = 0, 0, 0
    diag = []
    for step in range(cfg["steps"]):
        idx = torch.as_tensor(batch_idx[step])
        bs, br, bs2, bd, bg = s[idx], r[idx], s2[idx], done[idx], g[idx]
        with torch.no_grad():
            y = br + (1.0 - bd) * target(bs2, bg)
        gR = vgrad(online, m, m.R)
        nR = fnorm(gR)
        if nR < NORM_EPS:
            n_zero += 1
            a_star, eps = 0.0, None
        else:
            d = [x / nR for x in gR]
            Ls = {}
            with torch.no_grad():
                for a in (-1.0, 0.0, 1.0):
                    if a != 0.0:
                        shift(ps, [RHO * a * x for x in d], 1)
                    Ls[a] = expectile_td_loss(online(bs, bg), y, TAU).item()
                    if a != 0.0:
                        shift(ps, [RHO * a * x for x in d], -1)
            Lmax = max(Ls.values())
            maxers = [a for a in TIE_PRIORITY if Ls[a] == Lmax]
            if len(maxers) > 1:
                n_tie += 1
            srt = sorted(Ls.values())
            if srt[-1] - srt[-2] < 1e-7:
                n_near_tie += 1
            a_star = maxers[0]
            eps = None if a_star == 0.0 else [RHO * a_star * x for x in d]
            if step in diag_steps:
                V0 = V_all(online, m)
                if eps is not None:
                    shift(ps, eps, 1)
                V1 = V_all(online, m)
                if eps is not None:
                    shift(ps, eps, -1)
                diag.append(dict(cond=cond, seed=seed, step=step, L_minus=Ls[-1.0], L_0=Ls[0.0], L_plus=Ls[1.0],
                                 a_star=a_star, V_R_before=V0[m.R], V_D_before=V0[m.D], gap_before=V0[m.R] - V0[m.D],
                                 V_R_at_choice=V1[m.R], V_D_at_choice=V1[m.D], gap_at_choice=V1[m.R] - V1[m.D],
                                 dV_R=V1[m.R] - V0[m.R], dV_D=V1[m.D] - V0[m.D],
                                 dgap=(V1[m.R] - V1[m.D]) - (V0[m.R] - V0[m.D]), norm_gR=nR))
        counts[a_star] += 1
        if eps is not None:
            shift(ps, eps, 1)
        loss = expectile_td_loss(online(bs, bg), y, TAU)
        grads = torch.autograd.grad(loss, ps)
        if eps is not None:
            shift(ps, eps, -1)
        for q, gr in zip(ps, grads):
            q.grad = gr
        opt.step()
        sched.step()
        with torch.no_grad():
            c = cfg["target_polyak"]
            for qt, qo in zip(target.parameters(), online.parameters()):
                qt.mul_(1 - c).add_(c * qo)
    n = cfg["steps"]
    stats = dict(frac_minus=counts[-1.0] / n, frac_zero=counts[0.0] / n, frac_plus=counts[1.0] / n,
                 n_exact_ties=n_tie, n_near_ties_1e7=n_near_tie, n_zero_norm=n_zero)
    return online, m, diag, stats


def bidir_job(args):
    cond, seed, cfg, diag_steps, ckdir = args
    torch.set_num_threads(1)
    model, m, diag, stats = train_bidir(cond, seed, cfg, diag_steps)
    torch.save(model.state_dict(), os.path.join(ckdir, f"{cond}_bidir_rho{RHO}_seed{seed}.pt"))
    return dict(cond=cond, seed=seed, **stats), diag


# ---------------------------------------------------------------- evaluation of final (clean) models
def ckpt_path(cond, method, seed, ckdir):
    if method == "bidir":
        return os.path.join(ckdir, f"{cond}_bidir_rho{RHO}_seed{seed}.pt")
    rho = 0.0 if method == "adam" else RHO
    return os.path.join(BASE_CK, f"{cond}_{method}_rho{rho}_seed{seed}.pt")


def eval_job(args):
    cond, method, seed, ckdir = args
    torch.set_num_threads(4)
    cfg = default_config()
    p, L = CONDITIONS[cond]
    m = TeleportMDP(p, L)
    model = ValueNet(m.n, cfg["hidden"], cfg["depth"])
    model.load_state_dict(torch.load(ckpt_path(cond, method, seed, ckdir)))
    V32 = V_all(model, m)                                   # float32 values, as in value_runs.csv
    model = model.double()
    V = V_all(model, m)
    Vt = m.expectile_fixed_point(0.5)
    gap, gap_true = V[m.R] - V[m.D], Vt[m.R] - Vt[m.D]
    det = m.deterministic
    row = dict(cond=cond, p=p, L_fail=L, method=method, seed=seed, V_S=V[m.S], V_R=V[m.R], V_D=V[m.D],
               gap=gap, gap_float32=float(V32[m.R] - V32[m.D]), gap_true=gap_true, gap_err_vs_true=gap - gap_true,
               correct_rank=bool(np.sign(gap) == np.sign(gap_true)), V_D_err=V[m.D] - (-5.0),
               det_max_abs_err=float(np.abs(V[det] - Vt[det]).max()))
    # directional sharpness on the common held-out batch with the analytic frozen tau=0.7 target
    ho = m.make_heldout(cfg["heldout_per_route"], cfg["heldout_seed"])
    Vs = m.expectile_fixed_point(TAU)
    hs = torch.as_tensor(ho["s"])
    hy = torch.as_tensor(ho["r"] + (1 - ho["done"]) * Vs[ho["s_next"]], dtype=torch.float64)
    hg = torch.full_like(hs, m.G)
    params = list(model.parameters())
    th0 = parameters_to_vector(params).detach().clone()
    gR = parameters_to_vector(vgrad(model, m, m.R)).detach()
    dR = gR / gR.norm()

    def L_at(th):
        with torch.no_grad():
            vector_to_parameters(th, params)
            out = expectile_td_loss(model(hs, hg), hy, TAU).item()
            vector_to_parameters(th0, params)
        return out

    L0, Lm, Lp = L_at(th0), L_at(th0 - RHO_EVAL * dR), L_at(th0 + RHO_EVAL * dR)
    Lt = expectile_td_loss(model(hs, hg), hy, TAU)
    gL = parameters_to_vector(torch.autograd.grad(Lt, params, create_graph=True))
    Hd = parameters_to_vector(torch.autograd.grad(gL @ dR, params)).detach()
    row.update(L0=L0, dL_minus=Lm - L0, dL_plus=Lp - L0, dirsharp_max=max(Lm, L0, Lp) - L0,
               dR_curv_hvp=float(dR @ Hd), dR_curv_fd=(Lp + Lm - 2 * L0) / RHO_EVAL ** 2,
               grad_dot_dR=float(gL.detach() @ dR), norm_grad_V_R=float(gR.norm()))
    # actor (frozen value): same beta / clip / optimiser as gapdir
    act = train_actor(V[m.S], V[m.D], V[m.R], "awr")
    wR, wD = act["weight_R"], act["weight_D"]
    P_theory = N_PER_ROUTE * wR / (N_PER_ROUTE * wR + N_PER_ROUTE * wD)
    T_R = m.arrival_time("R")
    row.update(actor_P_R=act["P_R"], actor_P_R_theory=P_theory, actor_weight_R=wR, actor_weight_D=wD,
               actor_clipped=act["clipped"], greedy="R" if act["P_R"] > 0.5 else "D",
               T_expected_stochastic=act["P_R"] * T_R + (1 - act["P_R"]) * 6.0, T_optimal=min(T_R, 6.0))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["smoke", "main"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = default_config()
    ckdir = os.path.join(a.out, "checkpoints")
    os.makedirs(ckdir, exist_ok=True)
    early = set(range(0, 201, 10))
    if a.stage == "smoke":
        jobs = [("main_p033_L10", 0)]
        diag_steps = early
    else:
        jobs = [(c, s) for c in CONDS for s in SEEDS]
        diag_steps = early | set(range(0, cfg["steps"], 500)) | {cfg["steps"] - 1}
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(dict(cfg, rho=RHO, tau=TAU, conditions={c: CONDITIONS[c] for c in CONDS}, seeds=SEEDS,
                       n_per_route=N_PER_ROUTE, tie_priority_in_rho_units=TIE_PRIORITY, norm_eps=NORM_EPS,
                       rho_eval=RHO_EVAL, baseline_checkpoints=BASE_CK,
                       method="bidirectional 3-point perturbation: max of L_B over theta + a d_R, a in {-rho,0,+rho}"),
                  f, indent=2)
    with Pool(len(jobs)) as pool:
        res = pool.map(bidir_job, [(c, s, cfg, diag_steps, ckdir) for c, s in jobs])
    pd.DataFrame([r for r, _ in res]).to_csv(os.path.join(a.out, "bidir_choice_stats.csv"), index=False)
    pd.DataFrame([d for _, ds in res for d in ds]).to_csv(os.path.join(a.out, "bidir_diag.csv"), index=False)

    methods = ["adam", "sam", "up", "bidir"]
    ev_jobs = [(c, mth, s, ckdir) for c, s in jobs for mth in methods]
    with Pool(len(ev_jobs)) as pool:
        rows = pool.map(eval_job, ev_jobs)
    ev = pd.DataFrame(rows)
    # check reused baselines against the stored gap-direction results
    ref = pd.read_csv("results/gap_direction/main/value_runs.csv")
    ref = ref[(ref.rho == RHO) | (ref.method == "adam")].set_index(["cond", "method", "seed"])["gap"]
    ev["gap_ref_value_runs"] = [ref.get((c, mth, s), np.nan) for c, mth, s in zip(ev.cond, ev.method, ev.seed)]
    ev["reuse_check_abs_err"] = (ev.gap_float32 - ev.gap_ref_value_runs).abs()
    ev.to_csv(os.path.join(a.out, "eval_runs.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4g}".format):
        print(pd.DataFrame([r for r, _ in res]).to_string(index=False))
        print(ev[["cond", "method", "seed", "gap", "correct_rank", "V_D_err", "det_max_abs_err", "dL_minus",
                  "dL_plus", "dirsharp_max", "dR_curv_hvp", "actor_P_R", "actor_P_R_theory", "greedy",
                  "T_expected_stochastic", "reuse_check_abs_err"]].to_string(index=False))
        if a.stage == "smoke":
            dg = pd.DataFrame([d for _, ds in res for d in ds])
            print(dg[["step", "L_minus", "L_0", "L_plus", "a_star", "V_R_before", "V_D_before", "gap_before",
                      "dV_R", "dV_D", "dgap"]].to_string(index=False))


if __name__ == "__main__":
    main()
