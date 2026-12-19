"""'Mean TD only at R' (R-local tau=0.5, tau=0.7 elsewhere) with Adam and with the bidirectional 3-point perturbation.

2x2 design (conditions main_p033_L10 and fav_p080_L10, seeds 0-4, rho_train=0.05):
    objective \\ optimiser     Adam                         bidirectional 3-point
    all-expectile (tau=0.7)   reused: gap_direction ckpt   reused: bidirectional_sam ckpt
    R-local Mean TD           trained here                 trained here

Mixed-tau loss (per transition, by the CURRENT state s_i):
    tau_i = 0.5 if s_i == R else 0.7;  weight_i = tau_i if delta_i >= 0 else 1 - tau_i;  loss = mean(weight_i delta_i^2)
R is the state designated by the environment definition (not discovered from data).

Usage:
    python local_mean_td.py smoke --out results/local_mean_td/smoke
    python local_mean_td.py main  --out results/local_mean_td/main
"""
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

from experiment import default_config
from gapdir import N_PER_ROUTE, SEEDS, ValueNet, V_all, fnorm, shift, train_actor, vgrad
from gapdir_mdp import CONDITIONS, TeleportMDP

RHO = 0.05                       # same as bidir.py
RHO_EVAL = 0.05
TIE_PRIORITY = (0.0, -1.0, 1.0)  # same as bidir.py
NORM_EPS = 1e-12
CONDS = ["main_p033_L10", "fav_p080_L10"]
REUSE = {("expectile", "adam"): "results/gap_direction/main/checkpoints/{cond}_adam_rho0.0_seed{seed}.pt",
         ("expectile", "bidir"): "results/bidirectional_sam/main/checkpoints/{cond}_bidir_rho0.05_seed{seed}.pt"}


def tau_vector(states, m, objective):
    """Per-transition tau from the current state s_i."""
    if objective == "expectile":
        return torch.full(states.shape, 0.7, dtype=torch.float64)
    return torch.where(states == m.R, torch.tensor(0.5, dtype=torch.float64), torch.tensor(0.7, dtype=torch.float64))


def mixed_loss(v, y, tau):
    delta = y - v
    tau = tau.to(v.dtype)
    w = torch.where(delta >= 0, tau, 1.0 - tau)
    return (w * delta.pow(2)).mean()


def fixed_point(m, objective):
    """Analytic fixed point: tau(s) = 0.5 at R for 'local_mean', else 0.7 (TeleportMDP backups with per-state tau)."""
    V = np.zeros(m.n)
    for _ in range(m.n + 2):
        newV = V.copy()
        for s in range(m.n):
            if s == m.G:
                continue
            tau = 0.5 if (objective == "local_mean" and s == m.R) else 0.7
            succ = m.successors(s)
            vals = np.array([-1.0 + (0.0 if s2 == m.G else V[s2]) for _, s2 in succ])
            pr = np.array([q for q, _ in succ])
            lo, hi = vals.min(), vals.max()
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                w = np.where(vals - mid >= 0, tau, 1 - tau)
                lo, hi = (mid, hi) if (pr * w * (vals - mid)).sum() > 0 else (lo, mid)
            newV[s] = 0.5 * (lo + hi)
        V = newV
    return V


def train(cond, objective, opt_name, seed, cfg, diag_steps):
    """Identical loop to gapdir.train (adam) / bidir.train_bidir (bidir), with the objective's per-state tau."""
    p, L = CONDITIONS[cond]
    m = TeleportMDP(p, L)
    data = m.make_dataset(N_PER_ROUTE, seed)
    rng = np.random.default_rng(10_000 * seed + 1)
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
    tau_all = tau_vector(s, m, objective).float()
    counts, n_tie, n_zero, diag = {-1.0: 0, 0.0: 0, 1.0: 0}, 0, 0, []
    for step in range(cfg["steps"]):
        idx = torch.as_tensor(batch_idx[step])
        bs, br, bs2, bd, bg, bt = s[idx], r[idx], s2[idx], done[idx], g[idx], tau_all[idx]
        with torch.no_grad():
            y = br + (1.0 - bd) * target(bs2, bg)
        eps = None
        if opt_name == "bidir":
            gR = vgrad(online, m, m.R)
            nR = fnorm(gR)
            a_star = 0.0
            if nR < NORM_EPS:
                n_zero += 1
            else:
                d = [x / nR for x in gR]
                Ls = {}
                with torch.no_grad():
                    for a in (-1.0, 0.0, 1.0):
                        if a != 0.0:
                            shift(ps, [RHO * a * x for x in d], 1)
                        Ls[a] = mixed_loss(online(bs, bg), y, bt).item()
                        if a != 0.0:
                            shift(ps, [RHO * a * x for x in d], -1)
                Lmax = max(Ls.values())
                maxers = [a for a in TIE_PRIORITY if Ls[a] == Lmax]
                n_tie += len(maxers) > 1
                a_star = maxers[0]
                eps = None if a_star == 0.0 else [RHO * a_star * x for x in d]
                if step in diag_steps:
                    V0 = V_all(online, m)
                    if eps is not None:
                        shift(ps, eps, 1)
                    V1 = V_all(online, m)
                    if eps is not None:
                        shift(ps, eps, -1)
                    diag.append(dict(cond=cond, objective=objective, seed=seed, step=step, L_minus=Ls[-1.0],
                                     L_0=Ls[0.0], L_plus=Ls[1.0], a_star=a_star, gap_before=V0[m.R] - V0[m.D],
                                     dV_R=V1[m.R] - V0[m.R], dV_D=V1[m.D] - V0[m.D],
                                     dgap=(V1[m.R] - V1[m.D]) - (V0[m.R] - V0[m.D])))
            counts[a_star] += 1
        if eps is not None:
            shift(ps, eps, 1)
        loss = mixed_loss(online(bs, bg), y, bt)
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
                 n_exact_ties=int(n_tie), n_zero_norm=n_zero) if opt_name == "bidir" else {}
    return online, m, diag, stats


def train_job(args):
    cond, objective, opt_name, seed, cfg, diag_steps, path = args
    torch.set_num_threads(1)
    model, m, diag, stats = train(cond, objective, opt_name, seed, cfg, diag_steps)
    torch.save(model.state_dict(), path)
    return dict(cond=cond, objective=objective, optimizer=opt_name, seed=seed, **stats), diag


def ckpt(cond, objective, opt_name, seed, ckdir):
    if (objective, opt_name) in REUSE:
        return REUSE[(objective, opt_name)].format(cond=cond, seed=seed)
    return os.path.join(ckdir, f"{cond}_{objective}_{opt_name}_seed{seed}.pt")


# ---------------------------------------------------------------- evaluation
def eval_job(args):
    cond, objective, opt_name, seed, ckdir = args
    torch.set_num_threads(4)
    cfg = default_config()
    p, L = CONDITIONS[cond]
    m = TeleportMDP(p, L)
    model = ValueNet(m.n, cfg["hidden"], cfg["depth"])
    model.load_state_dict(torch.load(ckpt(cond, objective, opt_name, seed, ckdir)))
    model = model.double()
    V = V_all(model, m)
    Vt = m.expectile_fixed_point(0.5)
    gap, gap_true = V[m.R] - V[m.D], Vt[m.R] - Vt[m.D]
    det = m.deterministic
    row = dict(cond=cond, p=p, L_fail=L, objective=objective, optimizer=opt_name, seed=seed,
               V_S=V[m.S], V_R=V[m.R], V_D=V[m.D], gap=gap, gap_true=gap_true, gap_abs_err=abs(gap - gap_true),
               correct_rank=bool(np.sign(gap) == np.sign(gap_true)), V_D_err=V[m.D] + 5.0,
               det_max_abs_err=float(np.abs(V[det] - Vt[det]).max()),
               V_R_fp_own_objective=fixed_point(m, objective)[m.R])
    act = train_actor(V[m.S], V[m.D], V[m.R], "awr")
    wR, wD = act["weight_R"], act["weight_D"]
    T_R = m.arrival_time("R")
    row.update(actor_P_R=act["P_R"], actor_P_R_theory=wR / (wR + wD), actor_weight_R=wR, actor_weight_D=wD,
               actor_clipped=act["clipped"], greedy="R" if act["P_R"] > 0.5 else "D",
               T_expected_stochastic=act["P_R"] * T_R + (1 - act["P_R"]) * 6.0, T_optimal=min(T_R, 6.0))

    # sharpness under two common evaluation losses (same held-out transitions for every model)
    ho = m.make_heldout(cfg["heldout_per_route"], cfg["heldout_seed"])
    hs = torch.as_tensor(ho["s"])
    hg = torch.full_like(hs, m.G)
    params = list(model.parameters())
    th0 = parameters_to_vector(params).detach().clone()
    gR = parameters_to_vector(vgrad(model, m, m.R)).detach()
    dR = gR / gR.norm()                                    # fixed once per model
    row["norm_grad_V_R"] = float(gR.norm())
    for tag, eval_obj in (("A", "expectile"), ("B", "local_mean")):
        Vs = fixed_point(m, eval_obj)
        hy = torch.as_tensor(ho["r"] + (1 - ho["done"]) * Vs[ho["s_next"]], dtype=torch.float64)
        ht = tau_vector(hs, m, eval_obj)

        def L_at(th):
            with torch.no_grad():
                vector_to_parameters(th, params)
                out = mixed_loss(model(hs, hg), hy, ht).item()
                vector_to_parameters(th0, params)
            return out

        L0, Lm, Lp = L_at(th0), L_at(th0 - RHO_EVAL * dR), L_at(th0 + RHO_EVAL * dR)
        Lt = mixed_loss(model(hs, hg), hy, ht)
        gL = parameters_to_vector(torch.autograd.grad(Lt, params, create_graph=True))
        Hd = parameters_to_vector(torch.autograd.grad(gL @ dR, params)).detach()
        row.update({f"{tag}_L0": L0, f"{tag}_grad_norm": float(gL.detach().norm()), f"{tag}_dL_minus": Lm - L0,
                    f"{tag}_dL_plus": Lp - L0, f"{tag}_dirsharp_max": max(Lm, L0, Lp) - L0,
                    f"{tag}_dR_curv_hvp": float(dR @ Hd), f"{tag}_dR_curv_fd": (Lp + Lm - 2 * L0) / RHO_EVAL ** 2})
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
        cond = "main_p033_L10"
        m = TeleportMDP(*CONDITIONS[cond])
        data = m.make_dataset(N_PER_ROUTE, 0)
        s = torch.as_tensor(data["s"]); s2 = torch.as_tensor(data["s_next"])
        tv = tau_vector(s, m, "local_mean")
        fromR = s == m.R
        check = dict(n_transitions=len(s), n_from_R=int(fromR.sum()),
                     n_from_R_success=int((fromR & (s2 == m.G)).sum()),
                     n_from_R_fail=int((fromR & (s2 != m.G)).sum()),
                     tau_from_R_unique=sorted(set(tv[fromR].tolist())),
                     tau_other_unique=sorted(set(tv[~fromR].tolist())),
                     tau_on_S_to_R=sorted(set(tv[(s == m.S) & (s2 == m.R)].tolist())))
        fp = {o: fixed_point(m, o) for o in ("expectile", "local_mean")}
        check.update({f"fp_{o}_gap": float(v[m.R] - v[m.D]) for o, v in fp.items()})
        check.update({f"fp_{o}_V_R": float(v[m.R]) for o, v in fp.items()})
        print("tau assignment / analytic check:", json.dumps(check, indent=1))
        jobs = [(cond, "local_mean", "adam", 0), (cond, "local_mean", "bidir", 0),
                (cond, "expectile", "adam", 0), (cond, "expectile", "bidir", 0)]   # last two: reproduction check
        paths = [os.path.join(ckdir, f"{c}_{o}_{op}_seed{sd}{'_repro' if o == 'expectile' else ''}.pt")
                 for c, o, op, sd in jobs]
        with Pool(4) as pool:
            res = pool.map(train_job, [(c, o, op, sd, cfg, early, pth) for (c, o, op, sd), pth in zip(jobs, paths)])
        rows = []
        for (c, o, op, sd), pth in zip(jobs, paths):
            mdl = ValueNet(m.n, cfg["hidden"], cfg["depth"]); mdl.load_state_dict(torch.load(pth))
            V = V_all(mdl, m)
            row = dict(objective=o, optimizer=op, V_R=V[m.R], V_D=V[m.D], gap=V[m.R] - V[m.D],
                       fp_gap=fp[o][m.R] - fp[o][m.D], fp_V_R=fp[o][m.R])
            if o == "expectile":
                ref = ValueNet(m.n, cfg["hidden"], cfg["depth"])
                ref.load_state_dict(torch.load(REUSE[(o, op)].format(cond=c, seed=sd)))
                row["max_abs_param_diff_vs_reused_ckpt"] = float(max(
                    (x - y).abs().max().item() for x, y in zip(mdl.parameters(), ref.parameters())))
            rows.append(row)
        with open(os.path.join(a.out, "smoke_check.json"), "w") as f:
            json.dump(dict(check, runs=rows, choice_stats=[r for r, _ in res]), f, indent=1, default=float)
        with pd.option_context("display.width", 200, "display.float_format", "{:.5g}".format):
            print(pd.DataFrame(rows).to_string(index=False))
            print(pd.DataFrame([r for r, _ in res]).to_string(index=False))
            dg = pd.DataFrame([d for _, ds in res for d in ds])
            print(dg[dg.objective == "local_mean"][["step", "L_minus", "L_0", "L_plus", "a_star", "gap_before",
                                                    "dV_R", "dV_D", "dgap"]].to_string(index=False))
        return

    diag_steps = early | set(range(0, cfg["steps"], 500))
    jobs = [(c, "local_mean", op, sd) for c in CONDS for op in ("adam", "bidir") for sd in SEEDS]
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(dict(cfg, n_per_route=N_PER_ROUTE, conditions={c: CONDITIONS[c] for c in CONDS}, seeds=SEEDS,
                       rho_train=RHO, rho_eval=RHO_EVAL, tie_priority_in_rho_units=TIE_PRIORITY,
                       objective_local_mean="tau=0.5 for transitions whose current state is R, 0.7 elsewhere",
                       reused={f"{k[0]}+{k[1]}": v for k, v in REUSE.items()}, eval_losses={"A": "all tau=0.7, target from all-expectile fixed point",
                                                  "B": "tau=0.5 at R / 0.7 elsewhere, target from mixed fixed point"}),
                  f, indent=2)
    with Pool(len(jobs)) as pool:
        res = pool.map(train_job, [(c, o, op, sd, cfg, diag_steps, ckpt(c, o, op, sd, ckdir))
                                   for c, o, op, sd in jobs])
    pd.DataFrame([r for r, _ in res if "frac_plus" in r]).to_csv(os.path.join(a.out, "bidir_choice_stats.csv"),
                                                                  index=False)
    pd.DataFrame([d for _, ds in res for d in ds]).to_csv(os.path.join(a.out, "bidir_diag.csv"), index=False)
    ev_jobs = [(c, o, op, sd, ckdir) for c in CONDS for o in ("expectile", "local_mean")
               for op in ("adam", "bidir") for sd in SEEDS]
    with Pool(len(ev_jobs)) as pool:
        rows = pool.map(eval_job, ev_jobs)
    ev = pd.DataFrame(rows)
    ev.to_csv(os.path.join(a.out, "eval_runs.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4g}".format):
        print(ev[["cond", "objective", "optimizer", "seed", "gap", "correct_rank", "gap_abs_err", "det_max_abs_err",
                  "actor_P_R", "greedy", "A_dirsharp_max", "B_dirsharp_max", "A_dR_curv_hvp",
                  "B_dR_curv_hvp"]].to_string(index=False))


if __name__ == "__main__":
    main()
