"""Directional-perturbation follow-up: same data, same tau=0.7 expectile TD loss, different SAM perturbation direction.

Methods (all tau = 0.7):
    adam  : no perturbation
    sam   : u = grad_theta L_B(theta; y)                 (standard SAM)
    up    : u = grad_theta V_theta(R, G)                 (R is only a probe for the direction)
    down  : u = -grad_theta V_theta(R, G)
    eps = rho * u / ||u||_2 over all value-network parameters; skipped if ||u|| < 1e-12.

Update: y detached once -> eps -> loss and gradient at theta + eps (same batch, same y; residual and expectile weight
recomputed there; no differentiation through eps) -> restore theta -> Adam step with that gradient -> one target update.

Usage:
    python directional.py --smoke --out results/directional/smoke
    python directional.py --out results/directional/main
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

import mdp
from experiment import ValueNet, default_config, expectile_td_loss, params_of, values_all_states

TAU = 0.7
METHODS = ("adam", "sam", "up", "down")
SWEEP_RHOS = [0.01, 0.05, 0.2, 0.5, 1.0]   # same values as the earlier SAM rho sweep
NORM_EPS = 1e-12


def flat_dot(a, b):
    return float(sum((x * y).sum() for x, y in zip(a, b)))


def flat_norm(a):
    return float(torch.sqrt(sum((x ** 2).sum() for x in a)))


def value_grad(model, state):
    """grad_theta V_theta(state, G) for a single probe state (does not touch .grad)."""
    v = model(torch.tensor([state]), torch.tensor([mdp.G])).sum()
    return list(torch.autograd.grad(v, params_of(model)))


@torch.no_grad()
def v_RD(model):
    V = values_all_states(model)
    return float(V[mdp.R]), float(V[mdp.D])


@torch.no_grad()
def shift(ps, eps, sign):
    for q, e in zip(ps, eps):
        q.add_(sign * e)


def direction(method, model, bs, bg, y):
    """Unnormalised perturbation direction u (list of tensors) for the given method."""
    ps = params_of(model)
    if method == "sam":
        return list(torch.autograd.grad(expectile_td_loss(model(bs, bg), y, TAU), ps))
    gR = value_grad(model, mdp.R)
    return gR if method == "up" else [-x for x in gR]


def perturbation_probe(model, eps):
    """Measured change of V(R), V(D), gap from theta to theta+eps, and the first-order prediction g . eps."""
    ps = params_of(model)
    gR, gD = value_grad(model, mdp.R), value_grad(model, mdp.D)
    R0, D0 = v_RD(model)
    shift(ps, eps, +1)
    R1, D1 = v_RD(model)
    shift(ps, eps, -1)
    nR, nD = flat_norm(gR), flat_norm(gD)
    pR, pD = flat_dot(gR, eps), flat_dot(gD, eps)
    return dict(V_R_before=R0, V_D_before=D0, V_R_after=R1, V_D_after=D1,
                dV_R=R1 - R0, dV_D=D1 - D0, dgap=(R1 - D1) - (R0 - D0),
                pred_dV_R=pR, pred_dV_D=pD, pred_dgap=pR - pD,
                norm_gR=nR, norm_gD=nD, cos_gR_gD=flat_dot(gR, gD) / (nR * nD + 1e-30))


def train(method, p, seed, rho, cfg, data, batch_idx, diag_steps):
    torch.manual_seed(seed)                       # identical init across methods (same as experiment.py)
    online = ValueNet(cfg["hidden"], cfg["depth"])
    target = copy.deepcopy(online)
    for q in target.parameters():
        q.requires_grad_(False)
    opt = torch.optim.Adam(online.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["steps"])
    ps = params_of(online)

    s = torch.as_tensor(data["s"]); r = torch.as_tensor(data["r"])
    s2 = torch.as_tensor(data["s_next"]); done = torch.as_tensor(data["done"])
    g = torch.full_like(s, mdp.G)
    diag, n_skipped = [], 0
    bs = bg = y = None

    for step in range(cfg["steps"]):
        idx = torch.as_tensor(batch_idx[step])
        bs, br, bs2, bd, bg = s[idx], r[idx], s2[idx], done[idx], g[idx]
        with torch.no_grad():
            y = br + (1.0 - bd) * target(bs2, bg)          # detached target, computed once per step

        eps = None
        if method != "adam":
            u = direction(method, online, bs, bg, y)
            un = flat_norm(u)
            if un < NORM_EPS:
                n_skipped += 1
            else:
                eps = [rho * x / un for x in u]
        if step in diag_steps and eps is not None:
            diag.append(dict(p=p, seed=seed, method=method, rho=rho, step=step, norm_u=un,
                             **perturbation_probe(online, eps)))

        if eps is not None:
            shift(ps, eps, +1)                              # theta + eps
        loss = expectile_td_loss(online(bs, bg), y, TAU)    # residual + weight recomputed at theta + eps
        grads = torch.autograd.grad(loss, ps)
        if eps is not None:
            shift(ps, eps, -1)                              # restore theta
        for q, gr in zip(ps, grads):
            q.grad = gr
        opt.step()
        sched.step()
        with torch.no_grad():
            c = cfg["target_polyak"]
            for qt, qo in zip(target.parameters(), online.parameters()):
                qt.mul_(1 - c).add_(c * qo)

    # Local probe at the final parameters (one time point): measured and first-order change under the final eps.
    final = {}
    if method != "adam":
        u = direction(method, online, bs, bg, y)
        un = flat_norm(u)
        if un >= NORM_EPS:
            final = {f"final_{k}": v for k, v in perturbation_probe(online, [rho * x / un for x in u]).items()}
    return online, diag, n_skipped, final


def run_job(args):
    p, seed, method, rho, cfg, diag_steps = args
    torch.set_num_threads(1)
    data = mdp.make_dataset(p, cfg["n_per_route"], seed=seed, fixed_counts=True)
    rng = np.random.default_rng(10_000 * seed + 1)           # same minibatch order as experiment.py
    batch_idx = rng.integers(0, len(data["s"]), size=(cfg["steps"], cfg["batch_size"]))
    t0 = time.time()
    model, diag, n_skipped, final = train(method, p, seed, rho, cfg, data, batch_idx, diag_steps)
    V = values_all_states(model)
    gap = float(V[mdp.R] - V[mdp.D])
    route = "shortcut" if gap > 0 else "detour"
    ana = mdp.analytic_summary(p, TAU)
    T = mdp.rollout(route, p, cfg["n_eval_episodes"], seed=20_000 + seed)
    row = dict(p=p, seed=seed, method=method, rho=rho if method != "adam" else np.nan,
               V_R=float(V[mdp.R]), V_D=float(V[mdp.D]), gap=gap, route=route,
               chooses_shortcut=route == "shortcut",
               correct_route=route == ("shortcut" if ana["gap_true"] > 0 else "detour"),
               expected_arrival_time=mdp.expected_arrival_time(route, p),
               rollout_mean_arrival_time=float(T.mean()), rollout_success_within_8=float((T <= 8).mean()),
               gap_true=ana["gap_true"], gap_expectile_fixed_point=ana["gap_expectile"],
               n_skipped=n_skipped, train_seconds=time.time() - t0, **final)
    row.update({f"V_{n}": float(V[i]) for i, n in enumerate(mdp.STATE_NAMES)})
    return row, diag


# ---------------------------------------------------------------- scalar sanity check
def scalar_check(p, rho, method, steps=20000, lr=0.05):
    """Learn a single value v for R against the fixed analytic tau=0.7 targets {-1 (p), -1 + V*(f1) (1-p)}.

    Full-batch expectation loss, plain gradient descent on the gradient at v + eps. With V(R) = v the value gradient
    is 1, so up: eps = +rho, down: eps = -rho; sam: eps = rho * sign(dL/dv). The exact stationary point for up/down is
    v = v* - eps, i.e. v* - rho (up) and v* + rho (down).
    """
    V_star = mdp.expectile_fixed_point(p, TAU)
    ys = torch.tensor([-1.0, -1.0 + V_star[mdp.FAIL[0]]], dtype=torch.float64)
    w = torch.tensor([p, 1 - p], dtype=torch.float64)

    def dL(v):
        d = ys - v
        wt = torch.where(d >= 0, TAU, 1 - TAU)
        return float((w * wt * (-2.0) * d).sum())

    v, hist = 0.0, []
    for _ in range(steps):
        if method == "up":
            e = rho
        elif method == "down":
            e = -rho
        elif method == "sam":
            gv = dL(torch.tensor(v, dtype=torch.float64))
            e = 0.0 if abs(gv) < NORM_EPS else rho * np.sign(gv)
        else:
            e = 0.0
        v -= lr * dL(torch.tensor(v + e, dtype=torch.float64))
        hist.append(v)
    v_star = float(V_star[mdp.R])
    exact = {"adam": v_star, "up": v_star - rho, "down": v_star + rho}.get(method, np.nan)
    tail = np.array(hist[-1000:])
    return dict(p=p, rho=rho, method=method, v_star=v_star, v_final=v, v_tail_mean=tail.mean(),
                v_tail_min=tail.min(), v_tail_max=tail.max(), v_exact=exact,
                abs_err_vs_exact=abs(v - exact) if not np.isnan(exact) else np.nan,
                shift=v - v_star, gap=v - float(V_star[mdp.D]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="p=0.45, seed 0, rho=0.05, dense early diagnostics")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--workers", type=int, default=100)
    ap.add_argument("--out", default="results/directional/main")
    a = ap.parse_args()
    cfg = default_config()
    os.makedirs(a.out, exist_ok=True)

    early = set(range(0, 201, 10))
    if a.smoke:
        diag_steps = early
        jobs = [(0.45, 0, m, 0.05) for m in METHODS]
    else:
        diag_steps = early | set(range(0, cfg["steps"], 500)) | {cfg["steps"] - 1}
        jobs = []
        for p in (0.20, 0.45, 0.80):
            for s in a.seeds:
                jobs.append((p, s, "adam", 0.0))
                rhos = [0.05] if p == 0.20 else SWEEP_RHOS
                jobs += [(p, s, m, rho) for m in ("sam", "up", "down") for rho in rhos]
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(dict(cfg, tau=TAU, methods=list(METHODS), sweep_rhos=SWEEP_RHOS, norm_eps=NORM_EPS,
                       diag_steps=sorted(diag_steps), n_jobs=len(jobs), smoke=a.smoke), f, indent=2)

    with Pool(min(a.workers, len(jobs))) as pool:
        res = pool.map(run_job, [(p, s, m, rho, cfg, diag_steps) for p, s, m, rho in jobs])
    runs = pd.DataFrame([r for r, _ in res])
    diag = pd.DataFrame([d for _, ds in res for d in ds])
    runs.to_csv(os.path.join(a.out, "runs.csv"), index=False)
    diag.to_csv(os.path.join(a.out, "perturbation_diag.csv"), index=False)

    ps_ = [0.45] if a.smoke else [0.20, 0.45, 0.80]
    rhos_ = [0.05] if a.smoke else SWEEP_RHOS
    sc = pd.DataFrame([scalar_check(p, rho, m) for p in ps_ for rho in rhos_ for m in METHODS])
    sc.to_csv(os.path.join(a.out, "scalar_check.csv"), index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.4f}".format):
        print(runs[["p", "seed", "method", "rho", "V_R", "V_D", "gap", "route", "n_skipped"]].to_string(index=False))
        if a.smoke:
            print(diag[["method", "step", "dV_R", "pred_dV_R", "dV_D", "pred_dV_D", "dgap", "pred_dgap",
                        "norm_gR", "cos_gR_gD"]].to_string(index=False))
        print(sc.to_string(index=False))
    print(f"wrote {a.out}/runs.csv, perturbation_diag.csv, scalar_check.csv, config.json")


if __name__ == "__main__":
    main()
