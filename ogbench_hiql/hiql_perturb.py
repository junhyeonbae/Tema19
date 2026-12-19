"""HIQL with a parameter-space perturbation of the VALUE update only (none / sam / up / pup).

The reward, expectile value loss, TD target, actor losses, optimiser and target update are those of
impls/agents/hiql.py (HIQLAgent methods are inherited unchanged). Only `update` differs:

    params theta (all modules). Value path P_V = modules_value + modules_goal_rep (V(s,g) = value_net(s, goal_rep([s;g]))
    -- goal_rep is shared with the target value, the low actor and the high-actor targets).
    1. actor gradient   g_act = grad_theta [low_actor_loss + high_actor_loss](theta)            (at the ORIGINAL theta)
    2. direction d on P_V (zero elsewhere):
         sam : grad_{P_V} value_loss(theta)                                   (same batch, same detached target)
         up  : grad_{P_V} mean_i V(tp_i, g_i)                                 (teleport probe: pre-jump states)
         pup : up-direction minus its component in rowspace(J_pres), J_pres = [grad_{P_V} V(pp_j, g_j)]_j
               (thin SVD of J via the float64 eigendecomposition of the m x m Gram J J^T;
               rank = #{sigma > RTOL * sigma_max}); no P x P matrix is formed
       eps = rho d / ||d||  (eps = 0 and counted if ||d|| < 1e-12, or for pup if ||u|| < SKIP_RTOL ||g_R||)
    3. value gradient   g_val = grad_theta value_loss(theta + eps). The TD target and the expectile weight inside
       value_loss are computed from self.network (target_value params + goal_rep at the UNPERTURBED theta), so they
       are detached and identical to the unperturbed ones. eps is never differentiated through.
    4. theta is never overwritten (theta + eps exists only inside step 3) -> "restore" is implicit;
       one Adam step on g_act + g_val; then the original target_update('value').
"""
from __future__ import annotations

import os
import sys

import jax
import jax.numpy as jnp
from jax.experimental import enable_x64
from jax.flatten_util import ravel_pytree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "impls"))
from agents.hiql import HIQLAgent, get_config  # noqa: E402

VALUE_PATH = ("modules_value", "modules_goal_rep")
NORM_EPS = 1e-12
RTOL_RANK = 1e-4      # on singular values of J from the float64 Gram eigendecomposition
SKIP_RTOL = 1e-6


def _vp(tree):
    return {k: tree[k] for k in VALUE_PATH}


def _full_eps(params, eps_vp):
    return {k: (eps_vp[k] if k in VALUE_PATH else jax.tree_util.tree_map(jnp.zeros_like, v)) for k, v in params.items()}


def _add(a, b):
    return jax.tree_util.tree_map(lambda x, y: x + y, a, b)


def _project64_impl(J, g):
    """u = g - P_row(J) g via the float64 eigendecomposition of the m x m Gram matrix J J^T (= thin SVD of J:
    J = U S V^T, P_row = V V^T = J^T U S^-2 U^T J restricted to sigma > RTOL_RANK sigma_max). No P x P matrix."""
    Jd, gd = J.astype(jnp.float64), g.astype(jnp.float64)
    lam, U = jnp.linalg.eigh(Jd @ Jd.T)
    sig = jnp.sqrt(jnp.clip(lam, 0.0))
    keep = sig > RTOL_RANK * sig[-1]
    a = U @ (jnp.where(keep, 1.0 / jnp.where(keep, lam, 1.0), 0.0) * (U.T @ (Jd @ gd)))
    u = gd - Jd.T @ a
    rel_res = jnp.abs(Jd @ u).max() / (jnp.linalg.norm(u) * sig[-1] + 1e-300)
    return u.astype(jnp.float32), keep.sum().astype(jnp.float32), sig[-1].astype(jnp.float32), \
        sig[0].astype(jnp.float32), rel_res.astype(jnp.float32)


with enable_x64():
    _project64_jit = jax.jit(_project64_impl)


def project64(J, g):
    with enable_x64():
        return _project64_jit(J, g)


class HIQLPerturbAgent(HIQLAgent):

    def V(self, params, s, g):
        v1, v2 = self.network.select("value")(s, g, params=params)
        return (v1 + v2) / 2

    @jax.jit
    def raw_dirs(self, batch, probe):
        """fp32 pieces at the current theta: SAM direction, Upward direction g_R, preservation Jacobian J (m x P)."""
        params = self.network.params
        g_sam = ravel_pytree(_vp(jax.grad(lambda p: self.value_loss(batch, p)[0])(params)))[0]
        g_up = ravel_pytree(_vp(jax.grad(lambda p: self.V(p, probe["tp_s"], probe["tp_g"]).mean())(params)))[0]

        def row(s, g):
            return ravel_pytree(_vp(jax.grad(lambda p: self.V(p, s[None], g[None]).sum())(params)))[0]

        J = jax.vmap(row)(probe["pp_s"], probe["pp_g"])
        return g_sam, g_up, J

    @jax.jit
    def sam_dir(self, batch):
        return ravel_pytree(_vp(jax.grad(lambda p: self.value_loss(batch, p)[0])(self.network.params)))[0]

    @jax.jit
    def up_dir(self, probe):
        params = self.network.params
        return ravel_pytree(_vp(jax.grad(lambda p: self.V(p, probe["tp_s"], probe["tp_g"]).mean())(params)))[0]

    @jax.jit
    def pup_pieces(self, probe):
        params = self.network.params
        g_up = ravel_pytree(_vp(jax.grad(lambda p: self.V(p, probe["tp_s"], probe["tp_g"]).mean())(params)))[0]

        def row(s, g):
            return ravel_pytree(_vp(jax.grad(lambda p: self.V(p, s[None], g[None]).sum())(params)))[0]

        return g_up, jax.vmap(row)(probe["pp_s"], probe["pp_g"])

    @staticmethod
    @jax.jit
    def make_eps(d, rho, gR):
        """eps = rho d/||d||; zero (and flagged) if ||d|| < NORM_EPS or ||d|| < SKIP_RTOL ||gR||."""
        n = jnp.linalg.norm(d)
        ok = (n > NORM_EPS) & (n > SKIP_RTOL * jnp.linalg.norm(gR))
        return jnp.where(ok, rho * d / jnp.where(ok, n, 1.0), 0.0), ok

    @jax.jit
    def apply_eps(self, batch, eps_flat):
        """Actor grads at theta, value grads at theta + eps (eps on modules_value + modules_goal_rep only),
        one Adam step on the sum, then the original target update."""
        new_rng, _ = jax.random.split(self.rng)
        params = self.network.params
        _, unravel = ravel_pytree(_vp(params))
        g_act = jax.grad(lambda p: self.low_actor_loss(batch, p)[0] + self.high_actor_loss(batch, p)[0])(params)
        pert = _add(params, _full_eps(params, unravel(eps_flat)))
        (vl, vinfo), g_val = jax.value_and_grad(lambda p: self.value_loss(batch, p), has_aux=True)(pert)
        new_network = self.network.apply_gradients(grads=_add(g_act, g_val))
        self.target_update(new_network, "value")
        return self.replace(network=new_network, rng=new_rng), {f"value/{k}": v for k, v in vinfo.items()}

    def update(self, batch, probe):
        mode, rho = self.config["perturb"], self.config["rho"]
        info = {}
        if mode == "none":
            eps = jnp.zeros(self.n_vp(), jnp.float32)
            ok = jnp.array(False)
        elif mode == "sam":
            d = self.sam_dir(batch)
            eps, ok = self.make_eps(d, rho, d)
        elif mode == "up":
            d = self.up_dir(probe)
            eps, ok = self.make_eps(d, rho, d)
        else:
            g_up, J = self.pup_pieces(probe)
            u, rank, smax, smin, res = project64(J, g_up)
            eps, ok = self.make_eps(u, rho, g_up)
            info.update(rank=rank, sig_max=smax, sig_min=smin, proj_rel_residual=res,
                        u_over_gR=jnp.linalg.norm(u) / jnp.linalg.norm(g_up))
        new, vinfo = self.apply_eps(batch, eps)
        info.update(vinfo, eps_norm=jnp.linalg.norm(eps), perturbed=ok.astype(jnp.float32))
        return new, info

    def n_vp(self):
        return int(sum(x.size for x in jax.tree_util.tree_leaves(_vp(self.network.params))))

    # ------------------------------------------------------------------ diagnostics (no state change)
    @jax.jit
    def _diag_eval(self, eps_flat, probe, diag, g_up, J):
        params = self.network.params
        _, unravel = ravel_pytree(_vp(params))
        pp = _add(params, _full_eps(params, unravel(eps_flat)))
        dtp = self.V(pp, diag["tp_s"], diag["tp_g"]) - self.V(params, diag["tp_s"], diag["tp_g"])
        dpp = self.V(pp, diag["pp_s"], diag["pp_g"]) - self.V(params, diag["pp_s"], diag["pp_g"])
        dtr = (self.V(pp, probe["tp_s"], probe["tp_g"]) - self.V(params, probe["tp_s"], probe["tp_g"])).mean()
        dptr = self.V(pp, probe["pp_s"], probe["pp_g"]) - self.V(params, probe["pp_s"], probe["pp_g"])
        return dict(eps_norm=jnp.linalg.norm(eps_flat), dV_tp_mean=dtp.mean(), dV_pp_mean=dpp.mean(),
                    absdV_pp_mean=jnp.abs(dpp).mean(), absdV_pp_max=jnp.abs(dpp).max(),
                    dV_tp_minus_pp=dtp.mean() - dpp.mean(), pred_dV_tp_train=g_up @ eps_flat,
                    dV_tp_train=dtr, absdV_pp_train_max=jnp.abs(dptr).max(),
                    max_abs_Jpres_eps=jnp.abs(J @ eps_flat).max())

    def diagnose(self, batch, probe, diag):
        """At the current theta: each candidate eps (same rho) and its immediate value change on fixed held-out
        diagnostic pairs (teleport states x goals, preservation states x goals) and on the training probe."""
        rho = self.config["rho"] if self.config["rho"] > 0 else 0.05
        g_sam, g_up, J = self.raw_dirs(batch, probe)
        u, rank, smax, smin, res = project64(J, g_up)
        out = dict(rank=rank, sig_max=smax, sig_min=smin, proj_rel_residual=res,
                   u_over_gR=jnp.linalg.norm(u) / jnp.linalg.norm(g_up), norm_gR=jnp.linalg.norm(g_up),
                   norm_gsam=jnp.linalg.norm(g_sam),
                   cos_sam_up=g_sam @ g_up / (jnp.linalg.norm(g_sam) * jnp.linalg.norm(g_up)))
        for name, d in (("sam", g_sam), ("up", g_up), ("pup", u)):
            e, _ = self.make_eps(d, rho, d)
            out.update({f"{name}_{k}": v for k, v in self._diag_eval(e, probe, diag, g_up, J).items()})
        return out


def make_config(perturb="none", rho=0.0):
    cfg = get_config()
    cfg.agent_name = "hiql_perturb"
    cfg.perturb = perturb
    cfg.rho = rho
    return cfg
