"""Train HIQL (+ value-update parameter perturbation) on an OGBench teleport task, with local CSV logs.

Same as OGBench's impls/main.py for: dataset (make_env_and_datasets + HGCDataset), config (hiql.get_config(), HIQL
hyperparameters high_alpha = low_alpha = 3), seeding (random / np.random / agent seed), batch sampling.
Differences (identical for all four methods): no evaluation during training (the env's teleport uses the global
np.random, which would make later minibatches depend on the policy); checkpoints only; local CSV logs.
The probe minibatch uses its own numpy Generator, so the training minibatch stream is the same for every method.

Usage: python train.py --env ENV --probes PROBES.npz --mode {none,sam,up,pup} --rho 0.05 --seed 0 --out DIR
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "impls"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from utils.datasets import Dataset, HGCDataset  # noqa: E402
from utils.env_utils import make_env_and_datasets  # noqa: E402
from utils.flax_utils import save_agent  # noqa: E402

from hiql_perturb import HIQLPerturbAgent, make_config  # noqa: E402

N_PROBE = 64


def probe_sampler(P, seed):
    rng = np.random.default_rng(10_000 + seed)

    def sample():
        g = P["goal_obs"][rng.integers(0, len(P["goal_obs"]), N_PROBE)]
        return dict(tp_s=jnp.asarray(P["tp_obs"][rng.integers(0, len(P["tp_obs"]), N_PROBE)]), tp_g=jnp.asarray(g),
                    pp_s=jnp.asarray(P["pp_obs"][rng.integers(0, len(P["pp_obs"]), N_PROBE)]), pp_g=jnp.asarray(g))
    return sample


def diag_set(P):
    return dict(tp_s=jnp.asarray(P["diag_tp_obs"]), tp_g=jnp.asarray(P["diag_goal_obs"]),
                pp_s=jnp.asarray(P["diag_pp_obs"]), pp_g=jnp.asarray(P["diag_goal_obs"]))


def setup(mode, rho, seed, probes, env_name="pointmaze-teleport-navigate-v0"):
    cfg = make_config(mode, rho)
    env, train_ds, _ = make_env_and_datasets(env_name, frame_stack=cfg["frame_stack"])
    train_ds = HGCDataset(Dataset.create(**train_ds), cfg)
    random.seed(seed)
    np.random.seed(seed)
    ex = train_ds.sample(1)
    agent = HIQLPerturbAgent.create(seed, ex["observations"], ex["actions"], cfg)
    P = dict(np.load(probes))
    return env, train_ds, agent, cfg, P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["none", "sam", "up", "pup"], required=True)
    ap.add_argument("--rho", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--save_steps", type=str, default="500000,1000000")
    ap.add_argument("--log_interval", type=int, default=5000)
    ap.add_argument("--diag_steps", type=str, default="1,1000,10000,50000,100000,200000,300000,400000,500000,"
                                                        "600000,700000,800000,900000,1000000")
    ap.add_argument("--env", default="pointmaze-teleport-navigate-v0")
    ap.add_argument("--probes", required=True, help="probes.npz written by probes.py for the same --env")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rho = 0.0 if a.mode == "none" else a.rho
    os.makedirs(a.out, exist_ok=True)
    env, ds, agent, cfg, P = setup(a.mode, rho, a.seed, a.probes, a.env)
    with open(os.path.join(a.out, "flags.json"), "w") as f:
        json.dump(dict(vars(a), rho_used=rho, env=a.env, config=cfg.to_dict(), n_probe=N_PROBE,
                       jax_devices=str(jax.devices()), perturbed_params="modules_value + modules_goal_rep",
                       n_params={k: int(sum(x.size for x in jax.tree_util.tree_leaves(v)))
                                 for k, v in agent.network.params.items()}), f, indent=2, default=str)
    sample_probe = probe_sampler(P, a.seed)
    diag = diag_set(P)
    save_steps = {int(x) for x in a.save_steps.split(",")}
    diag_steps = {int(x) for x in a.diag_steps.split(",")}
    logf = open(os.path.join(a.out, "train_log.csv"), "w", newline="")
    diagf = open(os.path.join(a.out, "diag_log.csv"), "w", newline="")
    lw = dw = None
    acc, n_unpert = {}, 0
    t0 = time.time()
    for i in range(1, a.steps + 1):
        batch = ds.sample(cfg["batch_size"])
        probe = sample_probe()
        if i in diag_steps:
            d = {k: float(v) for k, v in agent.diagnose(batch, probe, diag).items()}
            d = dict(step=i, mode=a.mode, seed=a.seed, **d)
            if dw is None:
                dw = csv.DictWriter(diagf, fieldnames=list(d))
                dw.writeheader()
            dw.writerow(d)
            diagf.flush()
        agent, info = agent.update(batch, probe)
        if a.mode != "none":
            n_unpert += int(float(info["perturbed"]) < 0.5) if i % 100 == 0 else 0   # sampled every 100 steps
        if i % a.log_interval == 0:
            row = dict(step=i, time=time.time() - t0, n_unperturbed_sampled=n_unpert,
                       **{k: float(v) for k, v in info.items()})
            if lw is None:
                lw = csv.DictWriter(logf, fieldnames=list(row))
                lw.writeheader()
            lw.writerow(row)
            logf.flush()
            print(f"step {i} {row['time']:.0f}s vloss {row['value/value_loss']:.4f} eps {row['eps_norm']:.4f}",
                  flush=True)
        if i in save_steps:
            save_agent(agent, a.out, i)
    logf.close()
    diagf.close()
    with open(os.path.join(a.out, "DONE"), "w") as f:
        f.write(f"{time.time() - t0:.1f}\n")


if __name__ == "__main__":
    main()
