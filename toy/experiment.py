"""Mean TD vs Expectile TD (Adam) vs Expectile TD (SAM+Adam) on the stochastic-shortcut MDP.

Usage (CPU only):
    python experiment.py --ps 0.45 --seeds 0 --out results/smoke          # smoke run
    python experiment.py --ps 0.20 0.45 0.80 --seeds 0 1 2 3 4 --out results/main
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

import mdp

METHODS = {
    # name: (tau, optimizer)
    "meanTD_adam": (0.5, "adam"),
    "expectileTD_adam": (0.7, "adam"),
    "expectileTD_sam": (0.7, "sam"),
}


def default_config():
    return dict(
        n_per_route=20,          # trajectories per route (p * n_per_route must be an integer)
        hidden=256, depth=2,     # MLP size
        lr=3e-4, batch_size=256, steps=20000,
        lr_schedule="cosine",   # 'cosine' (decay to 0, same for all methods) or 'constant'
        target_polyak=0.005,     # target <- (1 - c) target + c online, once per optimizer step
        rho=0.05,                # SAM training radius
        log_every=500,
        n_eval_episodes=1000,
        heldout_per_route=500, heldout_seed=10_000,   # held-out batch for sharpness (Bernoulli outcomes)
        sharp_rhos=[0.01, 0.05, 0.1, 0.5, 1.0], sharp_main_rho=0.05, sharp_n_random=64, sharp_dir_seed=777,
        sharp_tau=0.7,
    )


# ---------------------------------------------------------------- model
class ValueNet(nn.Module):
    """V(s, g) on one-hot(s) ++ one-hot(g)."""

    def __init__(self, hidden: int, depth: int):
        super().__init__()
        layers, d = [], 2 * mdp.N_STATES
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)
        self.register_buffer("eye", torch.eye(mdp.N_STATES))

    def forward(self, s: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([self.eye[s], self.eye[g]], dim=-1)).squeeze(-1)


def expectile_td_loss(v: torch.Tensor, y: torch.Tensor, tau: float) -> torch.Tensor:
    """loss = mean(weight * delta^2), delta = y - V(s,g), weight = tau if delta >= 0 else 1 - tau."""
    delta = y - v
    weight = torch.where(delta >= 0, torch.full_like(delta, tau), torch.full_like(delta, 1.0 - tau))
    return (weight * delta.pow(2)).mean()


def params_of(model):
    return [p for p in model.parameters() if p.requires_grad]


@torch.no_grad()
def values_all_states(model):
    s = torch.arange(mdp.N_STATES)
    return model(s, torch.full_like(s, mdp.G)).numpy()


# ---------------------------------------------------------------- training
def train_one(method: str, p: float, seed: int, cfg: dict, data: dict, batch_idx: np.ndarray):
    tau, opt_name = METHODS[method]
    torch.manual_seed(seed)                       # identical initial parameters across methods
    online = ValueNet(cfg["hidden"], cfg["depth"])
    target = copy.deepcopy(online)
    for q in target.parameters():
        q.requires_grad_(False)
    opt = torch.optim.Adam(online.parameters(), lr=cfg["lr"])
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["steps"])
             if cfg["lr_schedule"] == "cosine" else None)

    s = torch.as_tensor(data["s"]); r = torch.as_tensor(data["r"])
    s2 = torch.as_tensor(data["s_next"]); done = torch.as_tensor(data["done"])
    g = torch.full_like(s, mdp.G)
    V_ref = mdp.expectile_fixed_point(p, tau)
    curve = []

    for step in range(cfg["steps"]):
        idx = torch.as_tensor(batch_idx[step])     # identical minibatch order across methods
        bs, br, bs2, bd, bg = s[idx], r[idx], s2[idx], done[idx], g[idx]
        with torch.no_grad():                      # detached TD target, shared by both SAM passes
            y = br + (1.0 - bd) * target(bs2, bg)

        opt.zero_grad(set_to_none=True)
        loss = expectile_td_loss(online(bs, bg), y, tau)
        loss.backward()

        if opt_name == "sam":
            ps = params_of(online)
            with torch.no_grad():
                gnorm = torch.sqrt(sum((q.grad ** 2).sum() for q in ps))
                eps = [cfg["rho"] * q.grad / (gnorm + 1e-12) for q in ps]
                for q, e in zip(ps, eps):
                    q.add_(e)                      # ascend to theta + eps
            opt.zero_grad(set_to_none=True)
            expectile_td_loss(online(bs, bg), y, tau).backward()   # same batch, same y
            with torch.no_grad():
                for q, e in zip(ps, eps):
                    q.sub_(e)                      # restore theta before the Adam step

        opt.step()
        if sched is not None:
            sched.step()
        with torch.no_grad():                      # single target update per optimizer step
            c = cfg["target_polyak"]
            for qt, qo in zip(target.parameters(), online.parameters()):
                qt.mul_(1 - c).add_(c * qo)

        if step % cfg["log_every"] == 0 or step == cfg["steps"] - 1:
            V = values_all_states(online)
            curve.append(dict(p=p, seed=seed, method=method, step=step, train_loss=loss.item(),
                              V_R=V[mdp.R], V_D=V[mdp.D], gap=V[mdp.R] - V[mdp.D],
                              max_abs_err_vs_fixed_point=float(np.abs(V[:-1] - V_ref[:-1]).max())))
    return online, curve, V_ref


# ---------------------------------------------------------------- sharpness
def make_heldout(p: float, cfg: dict):
    """Held-out transitions + common frozen TD target from the analytic tau=0.7 expectile fixed point."""
    ho = mdp.make_dataset(p, cfg["heldout_per_route"], seed=cfg["heldout_seed"], fixed_counts=False)
    V_star = mdp.expectile_fixed_point(p, cfg["sharp_tau"])
    y = ho["r"] + (1.0 - ho["done"]) * V_star[ho["s_next"]].astype(np.float32)
    return torch.as_tensor(ho["s"]), torch.as_tensor(y, dtype=torch.float32)


def random_directions(model, n: int, seed: int):
    """Gaussian directions over all parameters, each normalised to unit global L2 norm. Same for every model."""
    gen = torch.Generator().manual_seed(seed)
    dirs = []
    for _ in range(n):
        d = [torch.randn(q.shape, generator=gen) for q in params_of(model)]
        nrm = torch.sqrt(sum((x ** 2).sum() for x in d))
        dirs.append([x / nrm for x in d])
    return dirs


def sharpness(model, hs, hy, cfg, dirs):
    tau = cfg["sharp_tau"]
    hg = torch.full_like(hs, mdp.G)
    ps = params_of(model)

    def loss_at(offsets=None):
        with torch.no_grad():
            if offsets is not None:
                for q, o in zip(ps, offsets):
                    q.add_(o)
            L = expectile_td_loss(model(hs, hg), hy, tau).item()
            if offsets is not None:
                for q, o in zip(ps, offsets):
                    q.sub_(o)
        return L

    model.zero_grad(set_to_none=True)
    L0_t = expectile_td_loss(model(hs, hg), hy, tau)
    L0_t.backward()
    gr = [q.grad.detach().clone() for q in ps]
    gnorm = torch.sqrt(sum((x ** 2).sum() for x in gr)).item()
    model.zero_grad(set_to_none=True)
    L0 = L0_t.item()

    out = dict(heldout_loss=L0, heldout_grad_norm=gnorm)
    for rho in cfg["sharp_rhos"]:
        out[f"sharp_sam1_rho{rho}"] = loss_at([rho * x / (gnorm + 1e-12) for x in gr]) - L0
        incs = [loss_at([rho * x for x in d]) - L0 for d in dirs]
        out[f"sharp_rand_mean_rho{rho}"] = float(np.mean(incs))
        out[f"sharp_rand_std_rho{rho}"] = float(np.std(incs))
    return out


# ---------------------------------------------------------------- one (p, seed) job
def run_job(args):
    p, seed, methods, cfg = args
    torch.set_num_threads(1)
    data = mdp.make_dataset(p, cfg["n_per_route"], seed=seed, fixed_counts=True)   # shared by all methods
    rng = np.random.default_rng(10_000 * seed + 1)
    batch_idx = rng.integers(0, len(data["s"]), size=(cfg["steps"], cfg["batch_size"]))
    hs, hy = make_heldout(p, cfg)
    ana = mdp.analytic_summary(p, cfg["sharp_tau"])
    rows, curves = [], []
    for method in methods:
        t0 = time.time()
        model, curve, V_ref = train_one(method, p, seed, cfg, data, batch_idx)
        V = values_all_states(model)
        gap = float(V[mdp.R] - V[mdp.D])
        route = "shortcut" if gap > 0 else "detour"
        T = mdp.rollout(route, p, cfg["n_eval_episodes"], seed=20_000 + seed)
        row = dict(p=p, seed=seed, method=method, tau=METHODS[method][0], optimizer=METHODS[method][1],
                   rho=cfg["rho"] if METHODS[method][1] == "sam" else np.nan,
                   V_R=float(V[mdp.R]), V_D=float(V[mdp.D]), V_S=float(V[mdp.S]), gap=gap,
                   gap_true=ana["gap_true"], gap_expectile_fixed_point=ana["gap_expectile"],
                   gap_fixed_point_own_tau=float(V_ref[mdp.R] - V_ref[mdp.D]),
                   max_abs_err_vs_fixed_point=float(np.abs(V[:-1] - V_ref[:-1]).max()),
                   route=route, correct_route=route == ("shortcut" if ana["gap_true"] > 0 else "detour"),
                   expected_arrival_time=mdp.expected_arrival_time(route, p),
                   rollout_mean_arrival_time=float(T.mean()), rollout_success_within_8=float((T <= 8).mean()),
                   final_train_loss=curve[-1]["train_loss"], train_seconds=time.time() - t0)
        row.update({f"V_{n}": float(V[i]) for i, n in enumerate(mdp.STATE_NAMES)})
        row.update({f"Vstar_{n}": float(V_ref[i]) for i, n in enumerate(mdp.STATE_NAMES)})
        if METHODS[method][0] == cfg["sharp_tau"]:
            dirs = random_directions(model, cfg["sharp_n_random"], cfg["sharp_dir_seed"])
            row.update(sharpness(model, hs, hy, cfg, dirs))
        rows.append(row)
        curves += curve
    return rows, curves


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ps", type=float, nargs="+", default=[0.45])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--rho", type=float, default=None, help="SAM training radius")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--lr_schedule", choices=["cosine", "constant"], default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="results/main")
    a = ap.parse_args()

    cfg = default_config()
    for k in ("rho", "steps", "lr", "lr_schedule"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(dict(cfg, ps=a.ps, seeds=a.seeds, methods=a.methods,
                       sharpness_protocol=("held-out batch: make_dataset(p, heldout_per_route, heldout_seed, "
                                           "Bernoulli outcomes); common frozen target y = r + (1-done) V*_0.7(s') "
                                           "with V* the analytic tau=0.7 expectile fixed point; loss = tau=0.7 "
                                           "expectile loss; sam1: theta + rho g/||g|| (g = held-out grad); rand: "
                                           "mean over sharp_n_random Gaussian directions with global L2 norm rho, "
                                           "same directions for every model")), f, indent=2)

    jobs = [(p, s, a.methods, cfg) for p in a.ps for s in a.seeds]
    with Pool(min(a.workers, len(jobs))) as pool:
        results = pool.map(run_job, jobs)
    rows = [r for rs, _ in results for r in rs]
    curves = [c for _, cs in results for c in cs]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "runs.csv"), index=False)
    pd.DataFrame(curves).to_csv(os.path.join(a.out, "curves.csv"), index=False)
    pd.DataFrame([mdp.analytic_summary(p) for p in a.ps]).to_csv(os.path.join(a.out, "analytic.csv"), index=False)

    cols = ["p", "seed", "method", "V_R", "V_D", "gap", "gap_fixed_point_own_tau", "max_abs_err_vs_fixed_point",
            "route", "rollout_mean_arrival_time", "rollout_success_within_8"]
    sc = [c for c in df.columns if c.startswith("sharp_") and f"rho{cfg['sharp_main_rho']}" in c and "std" not in c]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print(df[cols + sc].to_string(index=False))
    print(f"wrote {a.out}/runs.csv, curves.csv, analytic.csv, config.json")


if __name__ == "__main__":
    main()
