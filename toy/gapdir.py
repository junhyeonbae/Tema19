"""Gap-direction perturbation vs Upward / SAM / Adam on the configurable teleport MDP, plus a toy high-level actor.

Value methods (same data / init / minibatch order / schedule per (condition, seed)):
    mean : Mean TD (tau=0.5) + Adam               (expected-value reference)
    adam : Expectile TD (tau=0.7) + Adam
    sam  : + SAM, u = grad L
    up   : + Upward, u = grad V(R,G)
    gap  : + gap direction, u = grad [V(R,G) - V(D,G)]
eps = rho u / ||u||; skipped (and counted) if ||u|| < 1e-12. One detached target per step, gradient at theta+eps,
restore theta, Adam step, one target update.

High-level actor: categorical pi(w | S, G) over w in {D, R}, frozen value, fork records from the offline data,
weight = min(exp(beta (V(w,G) - V(S,G))), 100) as in impls/agents/hiql.py high_actor_loss; plus a BC baseline.

Usage:
    python gapdir.py smoke   --out results/gap_direction/smoke
    python gapdir.py main    --out results/gap_direction/main
    python gapdir.py flat    --out results/gap_direction/main      (after main; main condition, rho=0.05)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from experiment import default_config, expectile_td_loss
from flatness import lanczos
from gapdir_mdp import CONDITIONS, TeleportMDP

N_PER_ROUTE = 100
MAIN_RHO = 0.05
EXTRA_RHOS = [0.01, 0.2]           # fixed before running; applied to sam/up/gap in every condition
SEEDS = [0, 1, 2, 3, 4]
NORM_EPS = 1e-12
BETA, CLIP = 3.0, 100.0            # impls/agents/hiql.py: high_alpha=3.0, exp_a clipped at 100
ACTOR_LR, ACTOR_STEPS = 0.05, 3000
TAU_OF = {"mean": 0.5, "adam": 0.7, "sam": 0.7, "up": 0.7, "gap": 0.7}


class ValueNet(nn.Module):
    """Same architecture as experiment.ValueNet, with a configurable number of states."""

    def __init__(self, n_states, hidden, depth):
        super().__init__()
        layers, d = [], 2 * n_states
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)
        self.register_buffer("eye", torch.eye(n_states))

    def forward(self, s, g):
        return self.net(torch.cat([self.eye[s], self.eye[g]], dim=-1)).squeeze(-1)


def V_all(model, m):
    with torch.no_grad():
        s = torch.arange(m.n)
        return model(s, torch.full_like(s, m.G)).double().numpy()


def vgrad(model, m, state):
    v = model(torch.tensor([state]), torch.tensor([m.G])).sum()
    return list(torch.autograd.grad(v, list(model.parameters())))


def fdot(a, b):
    return float(sum((x * y).sum() for x, y in zip(a, b)))


def fnorm(a):
    return float(torch.sqrt(sum((x ** 2).sum() for x in a)))


@torch.no_grad()
def shift(ps, eps, sgn):
    for q, e in zip(ps, eps):
        q.add_(sgn * e)


def direction(method, model, m, bs, bg, y, tau):
    if method == "sam":
        return list(torch.autograd.grad(expectile_td_loss(model(bs, bg), y, tau), list(model.parameters())))
    gR = vgrad(model, m, m.R)
    if method == "up":
        return gR
    gD = vgrad(model, m, m.D)
    return [a - b for a, b in zip(gR, gD)]


def probe(model, m, eps):
    ps = list(model.parameters())
    gR, gD = vgrad(model, m, m.R), vgrad(model, m, m.D)
    V0 = V_all(model, m)
    shift(ps, eps, 1)
    V1 = V_all(model, m)
    shift(ps, eps, -1)
    pR, pD = fdot(gR, eps), fdot(gD, eps)
    nR, nD = fnorm(gR), fnorm(gD)
    return dict(dV_R=V1[m.R] - V0[m.R], dV_D=V1[m.D] - V0[m.D],
                dgap=(V1[m.R] - V1[m.D]) - (V0[m.R] - V0[m.D]),
                pred_dV_R=pR, pred_dV_D=pD, pred_dgap=pR - pD, norm_gR=nR, norm_gD=nD,
                norm_gR_minus_gD=fnorm([a - b for a, b in zip(gR, gD)]),
                cos_gR_gD=fdot(gR, gD) / (nR * nD + 1e-30))


def train(cond, method, rho, seed, cfg, diag_steps):
    p, L = CONDITIONS[cond]
    m = TeleportMDP(p, L)
    tau = TAU_OF[method]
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
    diag, n_skip = [], 0
    perturb = method in ("sam", "up", "gap")
    for step in range(cfg["steps"]):
        idx = torch.as_tensor(batch_idx[step])
        bs, br, bs2, bd, bg = s[idx], r[idx], s2[idx], done[idx], g[idx]
        with torch.no_grad():
            y = br + (1.0 - bd) * target(bs2, bg)
        eps = None
        if perturb:
            u = direction(method, online, m, bs, bg, y, tau)
            un = fnorm(u)
            if un < NORM_EPS:
                n_skip += 1
            else:
                eps = [rho * x / un for x in u]
                if step in diag_steps:
                    diag.append(dict(cond=cond, method=method, rho=rho, seed=seed, step=step, norm_u=un,
                                     **probe(online, m, eps)))
        if eps is not None:
            shift(ps, eps, 1)
        loss = expectile_td_loss(online(bs, bg), y, tau)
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
    return online, m, diag, n_skip


def value_job(args):
    cond, method, rho, seed, cfg, diag_steps, ckdir = args
    torch.set_num_threads(1)
    t0 = time.time()
    model, m, diag, n_skip = train(cond, method, rho, seed, cfg, diag_steps)
    torch.save(model.state_dict(), os.path.join(ckdir, f"{cond}_{method}_rho{rho}_seed{seed}.pt"))
    V = V_all(model, m)
    Vt = m.expectile_fixed_point(0.5)
    Ve = m.expectile_fixed_point(0.7)
    gap, gap_true = V[m.R] - V[m.D], Vt[m.R] - Vt[m.D]
    det = m.deterministic
    det_names = [m.names[i] for i in det]
    err = V[det] - Vt[det]
    row = dict(cond=cond, p=m.p, L_fail=m.L_fail, method=method, rho=rho, seed=seed, tau=TAU_OF[method],
               V_S=V[m.S], V_R=V[m.R], V_D=V[m.D], gap=gap, gap_true=gap_true,
               gap_expectile_fp=Ve[m.R] - Ve[m.D], gap_err_vs_true=gap - gap_true,
               route_value="R" if gap > 0 else "D", correct_rank=np.sign(gap) == np.sign(gap_true),
               V_D_err=V[m.D] - Vt[m.D], V_R_err_vs_true=V[m.R] - Vt[m.R], V_R_err_vs_expectile=V[m.R] - Ve[m.R],
               det_max_abs_err=float(np.abs(err).max()), det_mean_abs_err=float(np.abs(err).mean()),
               detour_chain_max_abs_err=float(np.abs(V[m.DETOUR_PATH[1:-1]] - Vt[m.DETOUR_PATH[1:-1]]).max()),
               fail_chain_max_abs_err=float(np.abs(V[m.FAIL_PATH[2:-1]] - Vt[m.FAIL_PATH[2:-1]]).max()),
               n_skipped=n_skip, train_seconds=time.time() - t0)
    row.update({f"err_{n}": float(e) for n, e in zip(det_names, err)})
    row.update({f"V_{n}": float(V[i]) for i, n in enumerate(m.names)})
    return row, diag


# ---------------------------------------------------------------- high-level actor
def train_actor(V_S, V_D, V_R, mode, n_D=N_PER_ROUTE, n_R=N_PER_ROUTE):
    """Categorical pi(w|S,G), w in {D, R}; logits init 0; full-batch Adam on the fork records."""
    torch.manual_seed(0)
    logits = torch.zeros(2, requires_grad=True)          # [D, R]
    w_idx = torch.tensor([0] * n_D + [1] * n_R)
    if mode == "bc":
        wt = torch.ones(n_D + n_R)
    else:
        A = torch.tensor([V_D - V_S] * n_D + [V_R - V_S] * n_R, dtype=torch.float32)
        wt = torch.clamp(torch.exp(BETA * A), max=CLIP)
    opt = torch.optim.Adam([logits], lr=ACTOR_LR)
    for _ in range(ACTOR_STEPS):
        opt.zero_grad()
        loss = -(wt * torch.log_softmax(logits, -1)[w_idx]).mean()
        loss.backward()
        opt.step()
    lo = float((logits[1] - logits[0]).detach())
    wD, wR = float(wt[0]), float(wt[-1])
    return dict(actor_logodds=lo, P_R=float(torch.sigmoid(torch.tensor(lo))),
                theory_logodds_noclip=0.0 if mode == "bc" else BETA * (V_R - V_D),
                theory_logodds_clipped=float(np.log(n_R * wR / (n_D * wD))),
                weight_D=wD, weight_R=wR, clipped=bool(mode != "bc" and max(wD, wR) >= CLIP))


def actors(runs):
    rows = []
    for _, r in runs.iterrows():
        m = TeleportMDP(r.p, int(r.L_fail))
        a = train_actor(r.V_S, r.V_D, r.V_R, "awr")
        rows.append(dict(cond=r.cond, method=r.method, rho=r.rho, seed=r.seed, value_gap=r.gap, **a))
    for cond, (p, L) in CONDITIONS.items():
        m = TeleportMDP(p, L)
        Vt = m.expectile_fixed_point(0.5)
        for seed in SEEDS:
            rows.append(dict(cond=cond, method="bc", rho=np.nan, seed=seed, value_gap=np.nan,
                             **train_actor(0, 0, 0, "bc")))
            rows.append(dict(cond=cond, method="oracle_trueV", rho=np.nan, seed=seed,
                             value_gap=Vt[m.R] - Vt[m.D], **train_actor(Vt[m.S], Vt[m.D], Vt[m.R], "awr")))
    df = pd.DataFrame(rows)
    df["p"] = df.cond.map(lambda c: CONDITIONS[c][0])
    df["L_fail"] = df.cond.map(lambda c: CONDITIONS[c][1])
    df["greedy"] = np.where(df.actor_logodds.abs() < 1e-6, "tie", np.where(df.P_R > 0.5, "R", "D"))
    T_R = df.apply(lambda r: TeleportMDP(r.p, int(r.L_fail)).arrival_time("R"), axis=1)
    df["T_expected_stochastic"] = df.P_R * T_R + (1 - df.P_R) * 6.0
    df["T_expected_greedy"] = np.where(df.greedy == "R", T_R, np.where(df.greedy == "D", 6.0, 0.5 * (T_R + 6.0)))
    df["T_optimal"] = np.minimum(T_R, 6.0)
    df["greedy_correct"] = df.T_expected_greedy == df.T_optimal
    df["logodds_err_vs_theory"] = df.actor_logodds - df.theory_logodds_clipped
    return df


# ---------------------------------------------------------------- flatness (main condition)
def flat_job(args):
    cond, method, rho, seed, ckdir = args
    torch.set_num_threads(4)
    cfg = default_config()
    p, L = CONDITIONS[cond]
    m = TeleportMDP(p, L)
    model = ValueNet(m.n, cfg["hidden"], cfg["depth"])
    model.load_state_dict(torch.load(os.path.join(ckdir, f"{cond}_{method}_rho{rho}_seed{seed}.pt")))
    model = model.double()
    ho = m.make_heldout(cfg["heldout_per_route"], cfg["heldout_seed"])
    Vs = m.expectile_fixed_point(0.7)
    hs = torch.as_tensor(ho["s"])
    hy = torch.as_tensor(ho["r"] + (1 - ho["done"]) * Vs[ho["s_next"]], dtype=torch.float64)
    hg = torch.full_like(hs, m.G)
    params = list(model.parameters())
    th0 = parameters_to_vector(params).detach().clone()

    def L_at(th):
        with torch.no_grad():
            vector_to_parameters(th, params)
            out = expectile_td_loss(model(hs, hg), hy, 0.7).item()
            vector_to_parameters(th0, params)
        return out

    Lt = expectile_td_loss(model(hs, hg), hy, 0.7)
    gL = parameters_to_vector(torch.autograd.grad(Lt, params, create_graph=True))

    def hvp(v):
        return parameters_to_vector(torch.autograd.grad(gL @ v, params, retain_graph=True)).detach()

    row = dict(cond=cond, method=method, rho=rho, seed=seed, L0=Lt.item(), grad_norm=float(gL.detach().norm()))
    tops = []
    for st in (0, 1):
        for mm in (20, 40):
            ev, res, k = lanczos(hvp, th0.numel(), mm, seed=1000 + st)
            row[f"lanczos_s{st}_m{mm}_top"] = ev[-1]
            row[f"lanczos_s{st}_m{mm}_resid"] = res
        tops.append(row[f"lanczos_s{st}_m40_top"])
        row[f"lanczos_s{st}_min"] = ev[0]
    row["lambda_max"] = max(tops)
    row["lambda_max_start_spread"] = float(np.ptp(tops))
    row["lambda_max_m20_vs_m40"] = abs(row["lanczos_s0_m20_top"] - row["lanczos_s0_m40_top"])
    gR = parameters_to_vector(vgrad(model, m, m.R)).detach()
    gD = parameters_to_vector(vgrad(model, m, m.D)).detach()
    for name, u in (("gap", gR - gD), ("R", gR)):
        d = u / u.norm()
        row[f"d{name}_curv_hvp"] = float(d @ hvp(d))
        L0 = Lt.item()
        for r in (1e-4, 1e-3, 1e-2):
            row[f"d{name}_curv_fd_{r:g}"] = (L_at(th0 + r * d) + L_at(th0 - r * d) - 2 * L0) / r ** 2
    row["norm_grad_gap"] = float((gR - gD).norm())
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["smoke", "main", "flat"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=110)
    a = ap.parse_args()
    cfg = default_config()
    ckdir = os.path.join(a.out, "checkpoints")
    os.makedirs(ckdir, exist_ok=True)
    early = set(range(0, 201, 10))

    if a.stage == "flat":
        jobs = [("main_p033_L10", "adam", 0.0, s, ckdir) for s in SEEDS]
        jobs += [("main_p033_L10", mth, rho, s, ckdir) for mth in ("sam", "up", "gap") for rho in (MAIN_RHO, 0.2)
                 for s in SEEDS]
        with Pool(len(jobs)) as pool:
            rows = pool.map(flat_job, jobs)
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(a.out, "flatness_main.csv"), index=False)
        with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4g}".format):
            print(df[["method", "rho", "seed", "L0", "grad_norm", "lambda_max", "lambda_max_start_spread",
                      "lambda_max_m20_vs_m40", "dgap_curv_hvp", "dgap_curv_fd_0.0001", "dgap_curv_fd_0.01",
                      "dR_curv_hvp"]].to_string(index=False))
        return

    if a.stage == "smoke":
        diag_steps = early
        jobs = [("main_p033_L10", mth, MAIN_RHO if mth in ("sam", "up", "gap") else 0.0, 0)
                for mth in ("mean", "adam", "sam", "up", "gap")]
    else:
        diag_steps = early | set(range(0, cfg["steps"], 500))
        jobs = []
        for cond in CONDITIONS:
            for s in SEEDS:
                jobs += [(cond, "mean", 0.0, s), (cond, "adam", 0.0, s)]
                jobs += [(cond, mth, rho, s) for mth in ("sam", "up", "gap") for rho in [MAIN_RHO] + EXTRA_RHOS]
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(dict(cfg, n_per_route=N_PER_ROUTE, conditions=CONDITIONS, main_rho=MAIN_RHO,
                       extra_rhos=EXTRA_RHOS, seeds=SEEDS, norm_eps=NORM_EPS, beta=BETA, clip=CLIP,
                       actor_lr=ACTOR_LR, actor_steps=ACTOR_STEPS, n_jobs=len(jobs),
                       diag_steps=sorted(diag_steps)), f, indent=2)
    with Pool(min(a.workers, len(jobs))) as pool:
        res = pool.map(value_job, [(c, mth, rho, s, cfg, diag_steps, ckdir) for c, mth, rho, s in jobs])
    runs = pd.DataFrame([r for r, _ in res])
    diag = pd.DataFrame([d for _, ds in res for d in ds])
    runs.to_csv(os.path.join(a.out, "value_runs.csv"), index=False)
    diag.to_csv(os.path.join(a.out, "perturbation_diag.csv"), index=False)
    act = actors(runs)
    act.to_csv(os.path.join(a.out, "actor_runs.csv"), index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print(runs[["cond", "method", "rho", "seed", "V_R", "V_D", "gap", "gap_true", "correct_rank", "V_D_err",
                    "det_max_abs_err", "n_skipped"]].to_string(index=False))
        if a.stage == "smoke":
            print(diag[["method", "step", "dV_R", "pred_dV_R", "dV_D", "pred_dV_D", "dgap", "pred_dgap",
                        "norm_gR", "norm_gR_minus_gD", "cos_gR_gD"]].to_string(index=False))
            print(act[["method", "value_gap", "actor_logodds", "theory_logodds_clipped", "P_R", "greedy",
                       "T_expected_stochastic"]].to_string(index=False))


if __name__ == "__main__":
    main()
