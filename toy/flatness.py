"""Flatness of the final (perturbation-removed) models at p=0.45, tau=0.7: Adam vs standard SAM vs Upward (rho=0.05).

Steps
  1. train (or load) the 15 checkpoints with the directional.py code path and verify the gaps against
     results/directional/main/runs.csv
  2. on the common frozen expectile TD loss (held-out batch + analytic V*_0.7 target, as in experiment.sharpness):
     lambda_max (Lanczos on Hessian-vector products), d_R^T H d_R (HVP and central differences),
     1-step gradient perturbation at rho_eval=0.05, L(theta), ||grad L||, gap, route
  3. 3D surface data for seed 0: theta + a*d1 + b*d2 with two fixed random orthonormal directions

Usage:
    python flatness.py --out results/directional/flatness
All measurements are done in float64 copies of the trained float32 models.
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

import directional
import mdp
from experiment import ValueNet, default_config, expectile_td_loss, make_heldout

P, TAU, RHO_TRAIN = 0.45, 0.7, 0.05
METHODS = ("adam", "sam", "up")
SEEDS = (0, 1, 2, 3, 4)
LANCZOS_M = (20, 40, 80)
LANCZOS_STARTS = (0, 1)
FD_RHOS = (1e-4, 1e-3, 1e-2, 5e-2)
ONESTEP_RHO = 0.05
SURF_SEED, SURF_DIR_SEED = 0, 2024


# ---------------------------------------------------------------- checkpoints
def train_job(args):
    method, seed, ckdir = args
    torch.set_num_threads(1)
    cfg = default_config()
    path = os.path.join(ckdir, f"{method}_seed{seed}.pt")
    if not os.path.exists(path):
        data = mdp.make_dataset(P, cfg["n_per_route"], seed=seed, fixed_counts=True)
        rng = np.random.default_rng(10_000 * seed + 1)        # same minibatch order as experiment/directional
        batch_idx = rng.integers(0, len(data["s"]), size=(cfg["steps"], cfg["batch_size"]))
        rho = 0.0 if method == "adam" else RHO_TRAIN
        model, _, _, _ = directional.train(method, P, seed, rho, cfg, data, batch_idx, diag_steps=set())
        torch.save(model.state_dict(), path)
    return path


def load(method, seed, ckdir):
    cfg = default_config()
    m = ValueNet(cfg["hidden"], cfg["depth"])
    m.load_state_dict(torch.load(os.path.join(ckdir, f"{method}_seed{seed}.pt")))
    return m.double()


# ---------------------------------------------------------------- loss / HVP helpers
class FrozenLoss:
    """Common frozen expectile TD loss L(theta) on the held-out batch, theta as a flat float64 vector."""

    def __init__(self, model, hs, hy):
        self.model, self.hs, self.hy = model, hs, hy.double()
        self.hg = torch.full_like(hs, mdp.G)
        self.params = [p for p in model.parameters()]
        self.theta0 = parameters_to_vector(self.params).detach().clone()

    def loss_at(self, theta):
        with torch.no_grad():
            vector_to_parameters(theta, self.params)
            L = expectile_td_loss(self.model(self.hs, self.hg), self.hy, TAU).item()
            vector_to_parameters(self.theta0, self.params)
        return L

    def values_at(self, theta):
        with torch.no_grad():
            vector_to_parameters(theta, self.params)
            s = torch.tensor([mdp.R, mdp.D])
            v = self.model(s, torch.full_like(s, mdp.G))
            vector_to_parameters(self.theta0, self.params)
        return float(v[0]), float(v[1])

    def grad(self):
        L = expectile_td_loss(self.model(self.hs, self.hg), self.hy, TAU)
        return parameters_to_vector(torch.autograd.grad(L, self.params)).detach(), L.item()

    def hvp_fn(self):
        L = expectile_td_loss(self.model(self.hs, self.hg), self.hy, TAU)
        g = parameters_to_vector(torch.autograd.grad(L, self.params, create_graph=True))

        def hvp(v):
            return parameters_to_vector(torch.autograd.grad(g @ v, self.params, retain_graph=True)).detach()
        return hvp


def lanczos(hvp, n, m, seed):
    """Lanczos with full reorthogonalisation. Returns sorted Ritz values and the residual bound of the top one."""
    gen = torch.Generator().manual_seed(seed)
    v = torch.randn(n, generator=gen, dtype=torch.float64)
    v /= v.norm()
    Q, alphas, betas = [v], [], []
    w = hvp(v)
    a = float(w @ v); alphas.append(a)
    w = w - a * v
    for _ in range(1, m):
        b = float(w.norm())
        if b < 1e-12:
            break
        v_new = w / b
        Qm = torch.stack(Q)
        for _ in range(2):                                   # full reorthogonalisation (twice is enough)
            v_new = v_new - Qm.T @ (Qm @ v_new)
        v_new /= v_new.norm()
        betas.append(b)
        w = hvp(v_new) - b * Q[-1]
        a = float(w @ v_new); alphas.append(a)
        w = w - a * v_new
        Q.append(v_new)
    b_next = float(w.norm())
    T = np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1)
    evals, evecs = np.linalg.eigh(T)
    return evals, abs(b_next * evecs[-1, -1]), len(alphas)


# ---------------------------------------------------------------- measurements
def measure(args):
    method, seed, ckdir = args
    torch.set_num_threads(4)
    cfg = default_config()
    hs, hy = make_heldout(P, cfg)
    model = load(method, seed, ckdir)
    F = FrozenLoss(model, hs, hy)
    n = F.theta0.numel()
    row = dict(p=P, seed=seed, method=method, rho_train=np.nan if method == "adam" else RHO_TRAIN, n_params=n)

    # value gap / route at the clean parameters
    vR, vD = F.values_at(F.theta0)
    row.update(V_R=vR, V_D=vD, gap=vR - vD, route="shortcut" if vR - vD > 0 else "detour",
               expected_return=-mdp.expected_arrival_time("shortcut" if vR - vD > 0 else "detour", P))

    # L, grad, 1-step gradient perturbation (same definition as experiment.sharpness, float64)
    g, L0 = F.grad()
    gn = float(g.norm())
    row.update(L0=L0, grad_norm=gn,
               onestep_rho0p05=F.loss_at(F.theta0 + ONESTEP_RHO * g / gn) - L0)

    # lambda_max via Lanczos; convergence diagnostics over m and start vectors
    hvp = F.hvp_fn()
    for st in LANCZOS_STARTS:
        for m in LANCZOS_M:
            ev, res, k = lanczos(hvp, n, m, seed=1000 + st)
            row[f"lanczos_s{st}_m{m}_top"] = ev[-1]
            row[f"lanczos_s{st}_m{m}_resid"] = res
            row[f"lanczos_s{st}_m{m}_iters"] = k          # < m means the Krylov space closed (beta ~ 0)
            if m == max(LANCZOS_M):
                row[f"lanczos_s{st}_top3"] = json.dumps([float(x) for x in ev[-3:][::-1]])
                row[f"lanczos_s{st}_min"] = ev[0]
    mmax = max(LANCZOS_M)
    row["lambda_max"] = max(row[f"lanczos_s{st}_m{mmax}_top"] for st in LANCZOS_STARTS)
    row["lambda_max_resid"] = max(row[f"lanczos_s{st}_m{mmax}_resid"] for st in LANCZOS_STARTS)
    row["lambda_max_start_spread"] = float(np.ptp([row[f"lanczos_s{st}_m{mmax}_top"] for st in LANCZOS_STARTS]))
    row["lambda_max_m40_vs_m80"] = abs(row[f"lanczos_s0_m40_top"] - row[f"lanczos_s0_m{mmax}_top"])

    # curvature along this model's own Upward direction d_R = grad V(R) / ||grad V(R)||
    vRt = model(torch.tensor([mdp.R]), torch.tensor([mdp.G])).sum()
    gR = parameters_to_vector(torch.autograd.grad(vRt, F.params)).detach()
    dR = gR / gR.norm()
    row["norm_grad_V_R"] = float(gR.norm())
    row["dR_curv_hvp"] = float(dR @ hvp(dR))
    row["dR_curv_over_lambda_max"] = row["dR_curv_hvp"] / row["lambda_max"]
    row["cos_dR_grad"] = float(dR @ g / gn)
    for r in FD_RHOS:
        Lp, Lm = F.loss_at(F.theta0 + r * dR), F.loss_at(F.theta0 - r * dR)
        row[f"dR_curv_fd_{r:g}"] = (Lp + Lm - 2 * L0) / r ** 2
    return row


def surface(args):
    """Loss change and chosen-route expected return on theta + a*d1 + b*d2 (seed SURF_SEED)."""
    method, ckdir, alphas = args
    torch.set_num_threads(4)
    cfg = default_config()
    hs, hy = make_heldout(P, cfg)
    F = FrozenLoss(load(method, SURF_SEED, ckdir), hs, hy)
    n = F.theta0.numel()
    gen = torch.Generator().manual_seed(SURF_DIR_SEED)       # same directions for every model
    d1 = torch.randn(n, generator=gen, dtype=torch.float64); d1 /= d1.norm()
    d2 = torch.randn(n, generator=gen, dtype=torch.float64)
    d2 -= (d2 @ d1) * d1; d2 /= d2.norm()
    L0 = F.loss_at(F.theta0)
    k = len(alphas)
    dL, gap = np.zeros((k, k)), np.zeros((k, k))
    for i, a in enumerate(alphas):
        for j, b in enumerate(alphas):
            th = F.theta0 + a * d1 + b * d2
            dL[i, j] = F.loss_at(th) - L0
            vR, vD = F.values_at(th)
            gap[i, j] = vR - vD
    ret = np.where(gap > 0, -mdp.expected_arrival_time("shortcut", P), -mdp.expected_arrival_time("detour", P))
    return method, dict(dL=dL, gap=gap, ret=ret, L0=L0, d1_dot_d2=float(d1 @ d2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/directional/flatness")
    ap.add_argument("--surf_range", type=float, default=None, help="half-width of the alpha/beta grid")
    ap.add_argument("--surf_n", type=int, default=41)
    a = ap.parse_args()
    ckdir = os.path.join(a.out, "checkpoints")
    os.makedirs(ckdir, exist_ok=True)

    # 1. checkpoints + reproduction check
    jobs = [(m, s, ckdir) for m in METHODS for s in SEEDS]
    with Pool(len(jobs)) as pool:
        pool.map(train_job, jobs)
    ref = pd.read_csv("results/directional/main/runs.csv")
    ref = ref[(ref.p == P) & (((ref.method == "adam")) | (ref.rho == RHO_TRAIN))].set_index(["method", "seed"])

    # 2. measurements
    with Pool(len(jobs)) as pool:
        rows = pool.map(measure, jobs)
    df = pd.DataFrame(rows)
    df["gap_in_directional_runs_csv"] = [ref.loc[(m, s), "gap"] for m, s in zip(df.method, df.seed)]
    df["gap_reproduction_abs_err"] = (df.gap - df.gap_in_directional_runs_csv).abs()
    df.to_csv(os.path.join(a.out, "flatness_runs.csv"), index=False)

    # paired comparison: Upward vs Adam, Upward vs SAM, per seed
    metrics = ["lambda_max", "dR_curv_hvp", "onestep_rho0p05", "L0", "grad_norm", "gap", "norm_grad_V_R"]
    piv = df.pivot(index="seed", columns="method", values=metrics)
    prs = []
    for base in ("adam", "sam"):
        for mtr in metrics:
            for s in SEEDS:
                u, b = piv.loc[s, (mtr, "up")], piv.loc[s, (mtr, base)]
                ok = b > 1e-3                                         # % only for clearly positive baselines
                prs.append(dict(comparison=f"up_vs_{base}", metric=mtr, seed=s, up=u, base=b, diff=u - b,
                                pct_change=100 * (u - b) / b if ok else np.nan))
    pr = pd.DataFrame(prs)
    pr.to_csv(os.path.join(a.out, "paired_up_vs_baselines.csv"), index=False)

    # 3. surfaces: pick a common range from the loss along d1 if not given
    if a.surf_range is None:
        a.surf_range = 40.0
    alphas = np.linspace(-a.surf_range, a.surf_range, a.surf_n)
    with Pool(3) as pool:
        surf = dict(pool.map(surface, [(m, ckdir, alphas) for m in METHODS]))
    np.savez(os.path.join(a.out, "surface_seed0.npz"), alphas=alphas,
             **{f"{m}_{k}": v for m, d in surf.items() for k, v in d.items()})

    cfg = dict(p=P, tau=TAU, rho_train=RHO_TRAIN, methods=METHODS, seeds=SEEDS, eval_dtype="float64",
               lanczos=dict(iterations=LANCZOS_M, start_seeds=[1000 + s for s in LANCZOS_STARTS],
                            reorthogonalisation="full, twice", reported="max over starts at m=80"),
               fd_rhos=FD_RHOS, onestep_rho=ONESTEP_RHO,
               surface=dict(seed=SURF_SEED, direction_seed=SURF_DIR_SEED, range=a.surf_range, n=a.surf_n,
                            directions="two Gaussian vectors, Gram-Schmidt, unit global L2 norm, shared by models"),
               frozen_loss="held-out batch (heldout_per_route, heldout_seed from experiment.default_config), "
                           "y = r + (1-done) V*_0.7(s'), tau=0.7 expectile loss")
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2, default=list)

    show = ["method", "seed", "gap", "route", "L0", "grad_norm", "onestep_rho0p05", "lambda_max",
            "lanczos_s0_m80_iters", "lanczos_s0_min",
            "lambda_max_resid", "lambda_max_start_spread", "lambda_max_m40_vs_m80", "dR_curv_hvp",
            "dR_curv_fd_0.0001", "dR_curv_fd_0.001", "dR_curv_fd_0.01", "dR_curv_fd_0.05", "norm_grad_V_R",
            "gap_reproduction_abs_err"]
    with pd.option_context("display.width", 300, "display.max_columns", 40, "display.float_format", "{:.5g}".format):
        print(df[show].to_string(index=False))
        for m, d in surf.items():
            print(m, "L0", d["L0"], "dL range", d["dL"].min(), d["dL"].max(), "gap range", d["gap"].min(),
                  d["gap"].max(), "route switch on grid:", bool((d["gap"] > 0).any() and (d["gap"] <= 0).any()))


if __name__ == "__main__":
    main()
