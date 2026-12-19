"""Projected Upward: raise V(R,G) along a direction that leaves the deterministic-state values unchanged to 1st order.

Per step (one detached TD target y per step, tau=0.7 expectile, same data / init / minibatch order / schedule /
target update as gapdir.train):
    g_R   = grad_theta V(R,G)
    J_det = [grad_theta V(s,G) for s in S_det]            (|S_det| x P, never a P x P matrix)
    thin SVD J_det = U diag(sig) Vh;  rank r = #{sig_i > RTOL_RANK * sig_1};  B = Vh[:r]  (orthonormal row-space basis)
    u     = g_R - B^T (B g_R)                               (projection of g_R onto null(J_det))
    eps   = rho u / ||u||       (skipped, counted, if ||u|| < SKIP_RTOL * ||g_R||)
    gradient of the same loss / batch / y at theta + eps -> restore theta -> Adam step -> one target update.
No backprop through eps.

Methods trained here
    up   : Upward, eps = rho g_R/||g_R||  (re-run only to log diagnostics; checked equal to the gap_direction ckpt)
    pup  : Projected Upward, always at +rho
    pos  : Projected one-sided SAM: L(theta) vs L(theta + rho u/||u||) on the same batch / y; update at the larger
           (tie -> origin). Main condition only.
    pupm : (auxiliary, stage 'matched') Projected Upward with g_R^T eps matched to Upward at the same theta:
           radius_t = rho ||g_R|| / ||u||  (so g_R^T eps = rho ||g_R||). Actual radius logged.
S_det = D, d1..d4, f1..f_{L_fail-2}  (fixed before running; S, R, G excluded).

Usage:
    python projected_upward.py smoke   --out results/projected_upward/smoke
    python projected_upward.py main    --out results/projected_upward/main
    python projected_upward.py matched --out results/projected_upward/main     (auxiliary, after main)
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
from torch.func import functional_call, grad, vmap
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from experiment import default_config, expectile_td_loss
from gapdir import N_PER_ROUTE, SEEDS, ValueNet, V_all, train_actor
from gapdir_mdp import CONDITIONS, TeleportMDP

RHO = 0.05
RHO_EVAL = 0.05
TAU = 0.7
RTOL_RANK = 1e-6          # effective rank of J_det: sig_i > RTOL_RANK * sig_max (float64 SVD)
SKIP_RTOL = 1e-6          # ||u|| < SKIP_RTOL * ||g_R||  -> no perturbation this step
CONDS = ["main_p033_L10", "fav_p080_L10"]
BASE_CK = "results/gap_direction/main/checkpoints"
GAPDIR_DIAG_STEPS = set(range(0, 201, 10)) | set(range(0, 20000, 500))   # diag steps of gapdir.py main
REUSED = {"adam": "{cond}_adam_rho0.0_seed{seed}.pt", "sam": "{cond}_sam_rho0.05_seed{seed}.pt",
          "up": "{cond}_up_rho0.05_seed{seed}.pt", "gap": "{cond}_gap_rho0.05_seed{seed}.pt"}


def s_det(m):
    return list(m.deterministic)


# ---------------------------------------------------------------- Jacobian / projection
def value_jacobian(model, m, states):
    """Rows = grad_theta V(s, G) for s in states, flattened in model.parameters() order (float64)."""
    params = {k: v.detach() for k, v in model.named_parameters()}
    bufs = {k: v for k, v in model.named_buffers()}
    gG = torch.tensor(m.G)

    def f(p, s):
        return functional_call(model, (p, bufs), (s.unsqueeze(0), gG.unsqueeze(0))).squeeze()

    J = vmap(grad(f), in_dims=(None, 0))(params, torch.tensor(states))
    return torch.cat([J[k].reshape(len(states), -1) for k, _ in model.named_parameters()], 1).double()


def projected_direction(model, m):
    J = value_jacobian(model, m, [m.R] + s_det(m))
    gR, Jd = J[0], J[1:]
    _, sig, Vh = torch.linalg.svd(Jd, full_matrices=False)
    r = int((sig > RTOL_RANK * sig[0]).sum())
    B = Vh[:r]
    u = gR - B.T @ (B @ gR)
    return dict(gR=gR, Jd=Jd, u=u, rank=r, sig_min_kept=float(sig[r - 1]), sig_max=float(sig[0]),
                sig_first_dropped=float(sig[r]) if r < len(sig) else 0.0)


def to_list(vec, ps):
    out, i = [], 0
    for q in ps:
        n = q.numel()
        out.append(vec[i:i + n].view_as(q).to(q.dtype))
        i += n
    return out


@torch.no_grad()
def shift(ps, eps, sgn):
    for q, e in zip(ps, eps):
        q.add_(sgn * e)


def probe(model, m, eps_vec, pd_, tag):
    """Effect of eps at the current theta (no change to the model)."""
    ps = list(model.parameters())
    V0 = V_all(model, m)
    saved = [q.detach().clone() for q in ps]             # exact restore (a +eps/-eps round trip is not exact
    shift(ps, to_list(eps_vec, ps), 1)                   # in float32 and would perturb the training run)
    V1 = V_all(model, m)
    with torch.no_grad():
        for q, sv in zip(ps, saved):
            q.copy_(sv)
    det = s_det(m)
    dV = V1 - V0
    Je = pd_["Jd"] @ eps_vec
    nR = float(pd_["gR"].norm())
    row = {f"{tag}_norm_eps": float(eps_vec.norm()),
           f"{tag}_max_abs_Jdet_eps": float(Je.abs().max()),
           f"{tag}_max_abs_Jdet_eps_rel": float(Je.abs().max() / (nR * eps_vec.norm() + 1e-30)),
           f"{tag}_pred_dV_R": float(pd_["gR"] @ eps_vec), f"{tag}_dV_R": float(dV[m.R]),
           f"{tag}_dV_D": float(dV[m.D]), f"{tag}_dgap": float(dV[m.R] - dV[m.D]), f"{tag}_dV_S": float(dV[m.S]),
           f"{tag}_max_abs_dV_det": float(np.abs(dV[det]).max()),
           f"{tag}_V_R_after": float(V1[m.R]), f"{tag}_V_D_after": float(V1[m.D]),
           f"{tag}_gap_after": float(V1[m.R] - V1[m.D])}
    row.update({f"{tag}_dV_{m.names[s]}": float(dV[s]) for s in det})
    return row, V0


# ---------------------------------------------------------------- training
def train(cond, method, seed, cfg, diag_steps):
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
    diag, n_skip, n_origin, n_plus, n_tie, ranks, radii = [], 0, 0, 0, 0, [], []
    for step in range(cfg["steps"]):
        idx = torch.as_tensor(batch_idx[step])
        bs, br, bs2, bd, bg = s[idx], r[idx], s2[idx], done[idx], g[idx]
        with torch.no_grad():
            y = br + (1.0 - bd) * target(bs2, bg)
        eps_vec, extra = None, {}
        if method == "up":
            # identical arithmetic to gapdir.direction('up') + eps = rho u / ||u||
            gR = list(torch.autograd.grad(online(torch.tensor([m.R]), torch.tensor([m.G])).sum(), ps))
            un = float(torch.sqrt(sum((x ** 2).sum() for x in gR)))
            eps = [RHO * x / un for x in gR]
            if step in GAPDIR_DIAG_STEPS:
                # gapdir.probe did a +eps/-eps round trip at these steps; reproduce it bit-for-bit
                shift(ps, eps, 1)
                shift(ps, eps, -1)
            if step in diag_steps:
                pd_ = projected_direction(online, m)
                u = pd_["u"]
                e_up = parameters_to_vector([e.double() for e in eps])
                e_pr = RHO * u / u.norm()
                r1, V0 = probe(online, m, e_up, pd_, "up")
                r2, _ = probe(online, m, e_pr, pd_, "proj")
                diag.append(dict(cond=cond, method=method, seed=seed, step=step, applied="up", rank=pd_["rank"],
                                 norm_gR=float(pd_["gR"].norm()), u_over_gR=float(u.norm() / pd_["gR"].norm()),
                                 V_R_before=V0[m.R], V_D_before=V0[m.D], gap_before=V0[m.R] - V0[m.D], **r1, **r2))
        else:
            pd_ = projected_direction(online, m)
            u, gRn = pd_["u"], float(pd_["gR"].norm())
            ranks.append(pd_["rank"])
            if float(u.norm()) < SKIP_RTOL * gRn:
                n_skip += 1
            else:
                radius = RHO * gRn / float(u.norm()) if method == "pupm" else RHO
                e_pr = radius * u / u.norm()
                eps_vec = e_pr
                if method == "pupm":
                    radii.append(radius)
                if method == "pos":
                    with torch.no_grad():
                        L0 = expectile_td_loss(online(bs, bg), y, TAU).item()
                        saved = [q.detach().clone() for q in ps]
                        shift(ps, to_list(e_pr, ps), 1)
                        Lp = expectile_td_loss(online(bs, bg), y, TAU).item()
                        for q, sv in zip(ps, saved):
                            q.copy_(sv)
                    if Lp == L0:
                        n_tie += 1
                    if Lp > L0:
                        n_plus += 1
                    else:
                        n_origin += 1
                        eps_vec = None
                    extra = dict(L_origin=L0, L_plus=Lp, chose_plus=bool(Lp > L0))
                if step in diag_steps:
                    e_up = RHO * pd_["gR"] / gRn
                    r1, V0 = probe(online, m, e_up, pd_, "up")
                    r2, _ = probe(online, m, e_pr, pd_, "proj")
                    diag.append(dict(cond=cond, method=method, seed=seed, step=step,
                                     applied="none" if eps_vec is None else "proj", rank=pd_["rank"],
                                     sig_min_kept=pd_["sig_min_kept"], sig_max=pd_["sig_max"],
                                     sig_first_dropped=pd_["sig_first_dropped"], norm_gR=gRn,
                                     u_over_gR=float(u.norm()) / gRn, radius=float(e_pr.norm()),
                                     V_R_before=V0[m.R], V_D_before=V0[m.D], gap_before=V0[m.R] - V0[m.D],
                                     **r1, **r2, **extra))
            if eps_vec is not None:
                eps = to_list(eps_vec, ps)
            else:
                eps = None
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
    stats = dict(cond=cond, method=method, seed=seed, n_skipped=n_skip,
                 rank_min=min(ranks) if ranks else np.nan, rank_max=max(ranks) if ranks else np.nan)
    if method == "pos":
        stats.update(frac_origin=n_origin / n, frac_plus=n_plus / n, n_exact_ties=n_tie)
    if method == "pupm":
        rr = np.array(radii)
        stats.update(radius_mean=rr.mean(), radius_median=np.median(rr), radius_p95=np.quantile(rr, 0.95),
                     radius_max=rr.max(), radius_over_rho_mean=rr.mean() / RHO)
    return online, m, diag, stats


def train_job(args):
    cond, method, seed, cfg, diag_steps, ckdir = args
    torch.set_num_threads(1)
    model, m, diag, stats = train(cond, method, seed, cfg, diag_steps)
    path = os.path.join(ckdir, f"{cond}_{method}_rho{RHO}_seed{seed}.pt")
    torch.save(model.state_dict(), path)
    if method == "up":
        ref = torch.load(os.path.join(BASE_CK, REUSED["up"].format(cond=cond, seed=seed)))
        stats["max_abs_param_diff_vs_reused_up_ckpt"] = float(max(
            (model.state_dict()[k] - ref[k]).abs().max() for k in ref))
    return stats, diag


# ---------------------------------------------------------------- evaluation of clean final models
def ckpt_path(cond, method, seed, ckdir):
    if method in REUSED:
        return os.path.join(BASE_CK, REUSED[method].format(cond=cond, seed=seed))
    return os.path.join(ckdir, f"{cond}_{method}_rho{RHO}_seed{seed}.pt")


def eval_job(args):
    cond, method, seed, ckdir = args
    torch.set_num_threads(4)
    cfg = default_config()
    p, L = CONDITIONS[cond]
    m = TeleportMDP(p, L)
    model = ValueNet(m.n, cfg["hidden"], cfg["depth"])
    model.load_state_dict(torch.load(ckpt_path(cond, method, seed, ckdir)))
    model = model.double()
    V = V_all(model, m)
    Vt = m.expectile_fixed_point(0.5)
    gap, gap_true = V[m.R] - V[m.D], Vt[m.R] - Vt[m.D]
    det = s_det(m)
    err = V[det] - Vt[det]
    row = dict(cond=cond, p=p, L_fail=L, method=method, seed=seed, V_S=V[m.S], V_R=V[m.R], V_D=V[m.D], gap=gap,
               gap_true=gap_true, gap_err=gap - gap_true, gap_abs_err=abs(gap - gap_true),
               correct_rank=bool(np.sign(gap) == np.sign(gap_true)), V_D_err=V[m.D] - Vt[m.D],
               V_R_err_vs_true=V[m.R] - Vt[m.R], det_max_abs_err=float(np.abs(err).max()),
               det_mean_abs_err=float(np.abs(err).mean()))
    row.update({f"err_{m.names[s]}": float(e) for s, e in zip(det, err)})
    act = train_actor(V[m.S], V[m.D], V[m.R], "awr")
    wR, wD = act["weight_R"], act["weight_D"]
    T_R = m.arrival_time("R")
    row.update(actor_P_R=act["P_R"], actor_P_R_theory=wR / (wR + wD), actor_clipped=act["clipped"],
               greedy="R" if act["P_R"] > 0.5 else "D", T_expected_stochastic=act["P_R"] * T_R + (1 - act["P_R"]) * 6,
               T_optimal=min(T_R, 6.0))
    if cond == "main_p033_L10":
        # sharpness on the common held-out batch with the analytic frozen tau=0.7 target
        ho = m.make_heldout(cfg["heldout_per_route"], cfg["heldout_seed"])
        Vs = m.expectile_fixed_point(TAU)
        hs = torch.as_tensor(ho["s"])
        hy = torch.as_tensor(ho["r"] + (1 - ho["done"]) * Vs[ho["s_next"]], dtype=torch.float64)
        hg = torch.full_like(hs, m.G)
        params = list(model.parameters())
        th0 = parameters_to_vector(params).detach().clone()

        def L_at(th):
            with torch.no_grad():
                vector_to_parameters(th, params)
                out = expectile_td_loss(model(hs, hg), hy, TAU).item()
                vector_to_parameters(th0, params)
            return out

        Lt = expectile_td_loss(model(hs, hg), hy, TAU)
        gL = parameters_to_vector(torch.autograd.grad(Lt, params, create_graph=True))
        pd_ = projected_direction(model, m)
        L0 = L_at(th0)
        row.update(L0=L0, grad_norm=float(gL.detach().norm()), eval_rank=pd_["rank"],
                   eval_u_over_gR=float(pd_["u"].norm() / pd_["gR"].norm()))
        for name, vec in (("dP", pd_["u"]), ("dR", pd_["gR"])):
            d = vec / vec.norm()
            Lm, Lp = L_at(th0 - RHO_EVAL * d), L_at(th0 + RHO_EVAL * d)
            Hd = parameters_to_vector(torch.autograd.grad(gL @ d, params, retain_graph=True)).detach()
            row.update({f"{name}_dL_minus": Lm - L0, f"{name}_dL_plus": Lp - L0,
                        f"{name}_dirsharp3": max(Lm, L0, Lp) - L0, f"{name}_curv_hvp": float(d @ Hd),
                        f"{name}_curv_fd": (Lp + Lm - 2 * L0) / RHO_EVAL ** 2, f"{name}_grad_dot": float(gL.detach() @ d)})
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["smoke", "main", "matched", "pup_only"])
    ap.add_argument("--rho", type=float, default=0.05, help="training radius (default 0.05; 'pup_only' for extra radii)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    global RHO
    RHO = a.rho                     # inherited by the forked workers
    cfg = default_config()
    ckdir = os.path.join(a.out, "checkpoints")
    os.makedirs(ckdir, exist_ok=True)
    early = set(range(0, 201, 10))
    if a.stage == "smoke":
        jobs = [("main_p033_L10", mth, 0) for mth in ("up", "pup")]
        diag_steps = early | set(range(0, cfg["steps"], 2000))
    elif a.stage == "main":
        jobs = [(c, mth, s) for c in CONDS for mth in ("up", "pup") for s in SEEDS]
        jobs += [("main_p033_L10", "pos", s) for s in SEEDS]
        diag_steps = early | set(range(0, cfg["steps"], 500)) | {cfg["steps"] - 1}
    elif a.stage == "pup_only":
        jobs = [(c, "pup", s) for c in CONDS for s in SEEDS]
        diag_steps = early | set(range(0, cfg["steps"], 500)) | {cfg["steps"] - 1}
    else:
        jobs = [(c, "pupm", s) for c in CONDS for s in SEEDS]
        diag_steps = early | set(range(0, cfg["steps"], 500)) | {cfg["steps"] - 1}
    m0 = TeleportMDP(*CONDITIONS["main_p033_L10"])
    conf = dict(cfg, stage=a.stage, rho=RHO, rho_eval=RHO_EVAL, tau=TAU, rtol_rank=RTOL_RANK, skip_rtol=SKIP_RTOL,
                conditions={c: CONDITIONS[c] for c in CONDS}, seeds=SEEDS, n_per_route=N_PER_ROUTE,
                S_det={c: [TeleportMDP(*CONDITIONS[c]).names[s] for s in s_det(TeleportMDP(*CONDITIONS[c]))]
                       for c in CONDS},
                excluded_from_S_det=["S", "R", "G"], reused_checkpoints={k: os.path.join(BASE_CK, v)
                                                                       for k, v in REUSED.items()},
                pos_tie_rule="origin", matched_rule="radius_t = rho * ||g_R|| / ||u|| (g_R^T eps = Upward's)",
                jobs=jobs, diag_steps=sorted(diag_steps))
    with open(os.path.join(a.out, f"config_{a.stage}{'_rho' + str(RHO) if a.stage == 'pup_only' else ''}.json"), "w") as f:
        json.dump(conf, f, indent=2)
    with Pool(len(jobs)) as pool:
        res = pool.map(train_job, [(c, mth, s, cfg, diag_steps, ckdir) for c, mth, s in jobs])
    stats = pd.DataFrame([r for r, _ in res])
    diag = pd.DataFrame([d for _, ds in res for d in ds])
    suffix = "" if a.stage == "main" else (f"_pup_rho{RHO}" if a.stage == "pup_only" else f"_{a.stage}")
    stats.to_csv(os.path.join(a.out, f"train_stats{suffix}.csv"), index=False)
    diag.to_csv(os.path.join(a.out, f"perturbation_diag{suffix}.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.4g}".format):
        print(stats.to_string(index=False))
        cols = ["method", "step", "rank", "u_over_gR", "up_norm_eps", "proj_norm_eps", "up_max_abs_Jdet_eps",
                "proj_max_abs_Jdet_eps", "up_pred_dV_R", "up_dV_R", "proj_pred_dV_R", "proj_dV_R",
                "up_max_abs_dV_det", "proj_max_abs_dV_det", "up_dgap", "proj_dgap"]
        print(diag[[c for c in cols if c in diag]].head(60).to_string(index=False))
    if a.stage in ("smoke", "pup_only"):
        return
    if a.stage == "main":
        methods = {"main_p033_L10": ["adam", "sam", "up", "gap", "pup", "pos"],
                   "fav_p080_L10": ["adam", "sam", "up", "gap", "pup"]}
        out_csv = "eval_runs.csv"
    else:
        methods = {c: ["pupm"] for c in CONDS}
        out_csv = "eval_runs_matched.csv"
    ev_jobs = [(c, mth, s, ckdir) for c in CONDS for mth in methods[c] for s in SEEDS]
    with Pool(len(ev_jobs)) as pool:
        rows = pool.map(eval_job, ev_jobs)
    ev = pd.DataFrame(rows)
    ev.to_csv(os.path.join(a.out, out_csv), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.4g}".format):
        print(ev.groupby(["cond", "method"], sort=False)[
            ["gap", "gap_abs_err", "correct_rank", "det_max_abs_err", "actor_P_R", "T_expected_stochastic"]
            + (["dP_dirsharp3", "dP_curv_hvp", "dR_dirsharp3"] if "dP_dirsharp3" in ev else [])].mean().to_string())


if __name__ == "__main__":
    main()
