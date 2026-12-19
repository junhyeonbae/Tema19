"""Smoke checks for hiql_perturb (seed 0, a few hundred warm-up steps of plain HIQL first).

A. rho = 0: every mode's update == the original HIQLAgent.update (all params, max |diff|).
B. rho > 0: low/high actor params after one update == original update (the actor gradient is taken at theta),
   target_value == tau * new_value + (1 - tau) * old_target (one target update), and the value-loss TD target / weight
   are those of the unperturbed network (checked by recomputing them from self.network before and after).
C. Immediate effect at the same theta: diagnose() for sam / up / pup.

Usage: python smoke_check.py OUT_DIR PROBES.npz   (pointmaze-teleport-navigate-v0)
"""
from __future__ import annotations

import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train import diag_set, probe_sampler, setup  # noqa: E402
from hiql_perturb import HIQLPerturbAgent, make_config  # noqa: E402
from agents.hiql import HIQLAgent  # noqa: E402


def maxdiff(a, b):
    return float(max(jnp.abs(x - y).max() for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b))))


def main(out, probes, warm=300):
    env, ds, agent, cfg, P = setup("none", 0.0, 0, probes)
    sp = probe_sampler(P, 0)
    for _ in range(warm):
        agent, _ = agent.update(ds.sample(cfg["batch_size"]), sp())
    batch, probe = ds.sample(cfg["batch_size"]), sp()
    res = {}
    orig = HIQLAgent(rng=agent.rng, network=agent.network, config=agent.config)
    ref, _ = orig.update(batch)
    for mode in ("none", "sam", "up", "pup"):
        for rho in (0.0, 0.05):
            if mode == "none" and rho > 0:
                continue
            ag = HIQLPerturbAgent(rng=agent.rng, network=agent.network,
                                  config=type(agent.config)({**agent.config, "perturb": mode, "rho": rho}))
            new, info = ag.update(batch, probe)
            p_new, p_ref, p_old = new.network.params, ref.network.params, agent.network.params
            r = dict(all_params_vs_original=maxdiff(p_new, p_ref),
                     low_actor_vs_original=maxdiff(p_new["modules_low_actor"], p_ref["modules_low_actor"]),
                     high_actor_vs_original=maxdiff(p_new["modules_high_actor"], p_ref["modules_high_actor"]),
                     value_vs_original=maxdiff(p_new["modules_value"], p_ref["modules_value"]),
                     goal_rep_vs_original=maxdiff(p_new["modules_goal_rep"], p_ref["modules_goal_rep"]),
                     target_rule_err=maxdiff(p_new["modules_target_value"], jax.tree_util.tree_map(
                         lambda v, t: v * cfg["tau"] + t * (1 - cfg["tau"]), p_new["modules_value"],
                         p_old["modules_target_value"])),
                     target_vs_original_minus_value_part=None,
                     eps_norm=float(info["eps_norm"]), perturbed=float(info["perturbed"]))
            res[f"{mode}_rho{rho}"] = r
            print(mode, rho, json.dumps(r))
    # TD target / weight: value_loss computes them from self.network only. Recompute them independently.
    def td(net):
        nv1, nv2 = net.select("target_value")(batch["next_observations"], batch["value_goals"])
        q = batch["rewards"] + cfg["discount"] * batch["masks"] * jnp.minimum(nv1, nv2)
        v1, v2 = net.select("target_value")(batch["observations"], batch["value_goals"])
        return q, q - (v1 + v2) / 2
    q0, a0 = td(agent.network)
    ag = HIQLPerturbAgent(rng=agent.rng, network=agent.network,
                          config=type(agent.config)({**agent.config, "perturb": "pup", "rho": 0.05}))
    # value loss at theta+eps evaluated two ways: (i) as used in update, (ii) with an explicitly rebuilt loss
    # whose target is q0/a0 computed above. Equal => target/weight are not affected by eps.
    from hiql_perturb import _add, _full_eps, _vp, project64
    from jax.flatten_util import ravel_pytree
    g_up, J = ag.pup_pieces(probe)
    u = project64(J, g_up)[0]
    e, _ = ag.make_eps(u, 0.05, g_up)
    unravel = ravel_pytree(_vp(agent.network.params))[1]
    pp = _add(agent.network.params, _full_eps(agent.network.params, unravel(e)))
    l_used = float(ag.value_loss(batch, pp)[0])
    v1, v2 = agent.network.select("value")(batch["observations"], batch["value_goals"], params=pp)
    q1 = batch["rewards"] + cfg["discount"] * batch["masks"] * agent.network.select("target_value")(
        batch["next_observations"], batch["value_goals"])[0]
    q2 = batch["rewards"] + cfg["discount"] * batch["masks"] * agent.network.select("target_value")(
        batch["next_observations"], batch["value_goals"])[1]
    w = lambda adv: jnp.where(adv >= 0, cfg["expectile"], 1 - cfg["expectile"])
    l_manual = float((w(a0) * (q1 - v1) ** 2).mean() + (w(a0) * (q2 - v2) ** 2).mean())
    res["value_loss_at_eps_used_vs_manual_unperturbed_target"] = abs(l_used - l_manual)
    print("value loss at theta+eps: used", l_used, "manual (target/weight from unperturbed net)", l_manual)
    # immediate effects
    dg = {k: float(v) for k, v in ag.diagnose(batch, probe, diag_set(P)).items()}
    res["diagnose_at_warm_theta"] = dg
    print(json.dumps(dg, indent=1))
    with open(os.path.join(out, "smoke_check.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    os.makedirs(sys.argv[1], exist_ok=True)
    main(sys.argv[1], sys.argv[2])
