"""Evaluate trained HIQL(+perturbation) checkpoints on an OGBench teleport task (CPU).

Per (run, task) the three linked levels are recorded:
 1. candidate values at the task's start state s0 and goal g (same s0/g for every method):
      teleport side  w_R,e = pre-jump probe states of detected entrance e (from the offline data)
      detour side    w_D,e = dataset state nearest (in xy) to the cell on the shortest path from s0 to g with BOTH
                             entrance cells blocked, at the same cell distance from s0 as entrance e (capped at the
                             last cell before the goal; 'detour_capped' flags this)
      s0 / g = the observation and goal returned by env.reset for the task (fixed seed), so full observations are used
      for antmaze as well
    V(w,g), AWR weight min(exp(beta (V(w,g) - V(s0,g))), 100), and the high actor's subgoal at s0 (cosine similarity
    of its mode to goal_rep([s0; w]) for each candidate).
 2. rollouts (eval_episodes per task, temperature 0 as in impls/main.py, fixed env seeds shared by all methods):
      approach  = came within one cell (4.0) of an entrance centre before the first teleport
      teleport  = an observed jump ||dxy|| > 1
      detour    = before any teleport reached a cell whose no-teleport distance to the goal is <= half of the start's
 3. success, steps to success, and a failure breakdown: trapped in the isolated exit cell (1,7) / teleported but
    failed elsewhere / never teleported and stalled (no detour progress) / never teleported, detour progress, timeout.
Also a dataset-level statistic of the high-actor AWR weights for (s, g, s_{t+25}) tuples whose segment contains a
jump vs not (fixed sample of tuples, same for all methods).

Usage: python eval_ogb.py --env ENV --probes PROBES.npz --run_dir RUN_DIR --step 1000000 --out CSV_DIR
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "impls"))

import flax  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import ogbench  # noqa: E402

from hiql_perturb import HIQLPerturbAgent, make_config  # noqa: E402

BETA, CLIP = 3.0, 100.0
ISOLATED_EXIT_IJ = (1, 7)
APPROACH_DIST = 4.0
EVAL_SEED_BASE = 777


def load_agent(run_dir, step, env):
    flags = json.load(open(os.path.join(run_dir, "flags.json")))
    cfg = make_config(flags["mode"], flags["rho_used"])
    ex_o = np.zeros((1,) + env.observation_space.shape, np.float32)   # shapes only; values come from the checkpoint
    ex_a = np.zeros((1,) + env.action_space.shape, np.float32)
    agent = HIQLPerturbAgent.create(flags["seed"], ex_o, ex_a, cfg)
    with open(os.path.join(run_dir, f"params_{step}.pkl"), "rb") as f:
        sd = pickle.load(f)["agent"]
    return flax.serialization.from_state_dict(agent, sd), flags


def bfs(maze, src):
    H, W = maze.shape
    dist = -np.ones((H, W), int)
    dist[src] = 0
    q = collections.deque([src])
    while q:
        i, j = q.popleft()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < H and 0 <= b < W and maze[a, b] == 0 and dist[a, b] < 0:
                dist[a, b] = dist[i, j] + 1
                q.append((a, b))
    return dist


def path_cells(maze, src, dst):
    d = bfs(maze, dst)
    cur, out = src, [src]
    while cur != dst:
        i, j = cur
        nxt = [(i + a, j + b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))
               if 0 <= i + a < maze.shape[0] and 0 <= j + b < maze.shape[1] and d[i + a, j + b] == d[i, j] - 1]
        cur = sorted(nxt)[0]
        out.append(cur)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--step", type=int, default=1_000_000)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--env", default="pointmaze-teleport-navigate-v0")
    ap.add_argument("--probes", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    env = ogbench.make_env_and_datasets(a.env, env_only=True)
    agent, flags = load_agent(a.run_dir, a.step, env)
    tag = dict(mode=flags["mode"], seed=flags["seed"], rho=flags["rho_used"], step=a.step)
    P = dict(np.load(a.probes))
    u = env.unwrapped
    maze = u.maze_map
    blocked = maze.copy()
    for ij in u._teleport_info["teleport_in_ijs"]:
        blocked[tuple(ij)] = 1
    dsd = np.load(os.path.expanduser(f"~/.ogbench/data/{a.env}.npz"))
    ds_obs = dsd["observations"]
    ds_xy = ds_obs[:, :2]

    def nearest_obs(xy):
        return ds_obs[np.argmin(np.linalg.norm(ds_xy - xy, axis=1))][None].astype(np.float32)
    tin = np.array(u._teleport_info["teleport_in_xys"])
    ent_c = P["entrance_centroids"]

    Vf = jax.jit(lambda s, g: agent.V(agent.network.params, s, g))
    rep = jax.jit(lambda s, w: agent.network.select("goal_rep")(jnp.concatenate([s, w], -1)))
    hmode = jax.jit(lambda s, g: agent.network.select("high_actor")(s, g, temperature=1.0).mode())
    actor = jax.jit(lambda s, g, key: agent.sample_actions(s, g, seed=key, temperature=0.0))

    cand_rows, ep_rows = [], []
    for t, ti in enumerate(u.task_infos, start=1):
        init_ij, goal_ij = tuple(ti["init_ij"]), tuple(ti["goal_ij"])
        ob0, info0 = env.reset(seed=EVAL_SEED_BASE * 100 + t * 1000, options=dict(task_id=t))
        s0 = np.asarray(ob0, np.float32)[None]
        g = np.asarray(info0["goal"], np.float32)[None]
        V_s0 = float(Vf(s0, g)[0])
        d_from_s0 = bfs(maze, init_ij)
        d_to_goal = bfs(maze, goal_ij)
        path = path_cells(blocked, init_ij, goal_ij)       # detour: entrance cells blocked
        h = np.asarray(hmode(s0, g))[0]
        for e in range(len(ent_c)):
            w_R = P["tp_obs"][P["tp_entrance"] == e]
            gg = np.repeat(g, len(w_R), 0)
            VR = np.asarray(Vf(w_R, gg))
            wR = np.minimum(np.exp(BETA * (VR - V_s0)), CLIP)
            e_ij = tuple(int(x) for x in u.xy_to_ij(ent_c[e]))
            k = int(d_from_s0[e_ij])
            capped = k > len(path) - 2
            d_cell = path[min(k, len(path) - 2)]
            w_D = nearest_obs(np.array(u.ij_to_xy(d_cell)))
            VD = float(Vf(w_D, g)[0])
            rR = np.asarray(rep(np.repeat(s0, len(w_R), 0), w_R)).mean(0)
            rD = np.asarray(rep(s0, w_D))[0]
            cos = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
            cand_rows.append(dict(**tag, task=t, entrance=e, entrance_ij=str(e_ij), entrance_cells_from_s0=k,
                                  detour_cell=str(d_cell), detour_capped=bool(capped), detour_path_len=len(path) - 1, V_s0=V_s0, V_R=float(VR.mean()), V_R_std=float(VR.std()),
                                  V_D=VD, gap_R_minus_D=float(VR.mean()) - VD, awr_w_R=float(wR.mean()),
                                  awr_w_R_clip_frac=float((wR >= CLIP).mean()),
                                  awr_w_D=float(min(np.exp(BETA * (VD - V_s0)), CLIP)),
                                  high_cos_R=cos(h, rR), high_cos_D=cos(h, rD),
                                  n_tp_states=int(len(w_R))))
        # rollouts
        key = jax.random.PRNGKey(EVAL_SEED_BASE + t)
        np.random.seed(EVAL_SEED_BASE + t)          # env teleport outcomes use the global np.random
        d0 = int(d_to_goal[init_ij])
        for ep in range(a.episodes):
            ob, info = env.reset(seed=EVAL_SEED_BASE * 100 + t * 1000 + ep, options=dict(task_id=t))
            goal = info["goal"]
            xs = [ob[:2].copy()]
            done, steps, success = False, 0, 0.0
            first_tp, approach, detour = None, False, False
            n_tp = 0
            while not done:
                key, sk = jax.random.split(key)
                act = np.clip(np.asarray(actor(ob, goal, sk)), -1, 1)
                ob, r, term, trunc, info = env.step(act)
                steps += 1
                xy = ob[:2].copy()
                if np.linalg.norm(xy - xs[-1]) > 1.0:
                    n_tp += 1
                    if first_tp is None:
                        first_tp = steps
                if first_tp is None:
                    if np.linalg.norm(tin - xy, axis=1).min() < APPROACH_DIST:
                        approach = True
                    c = tuple(int(v) for v in u.xy_to_ij(xy))
                    if 0 <= c[0] < maze.shape[0] and 0 <= c[1] < maze.shape[1] and d_to_goal[c] >= 0 \
                            and d_to_goal[c] <= d0 / 2:
                        detour = True
                xs.append(xy)
                success = info.get("success", 0.0)
                done = term or trunc or success > 0
            final_ij = tuple(int(v) for v in u.xy_to_ij(xs[-1]))
            if success:
                outcome = "success_via_teleport" if n_tp else "success_no_teleport"
            elif final_ij == ISOLATED_EXIT_IJ:
                outcome = "fail_trapped_isolated_exit"
            elif n_tp:
                outcome = "fail_teleported_other"
            elif detour:
                outcome = "fail_no_teleport_detour_progress"
            else:
                outcome = "fail_no_teleport_stalled"
            ep_rows.append(dict(**tag, task=t, episode=ep, success=bool(success), steps=steps,
                                n_teleports=n_tp, first_teleport_step=first_tp if first_tp else -1,
                                approached_entrance=approach, teleported=n_tp > 0, detour_progress=detour,
                                outcome=outcome, final_ij=str(final_ij),
                                min_noTP_dist_to_goal=int(min(d_to_goal[tuple(int(v) for v in u.xy_to_ij(x))]
                                                              for x in xs[::5])), d0_cells=d0))
    # dataset-level high-actor AWR weights: segments with / without a jump (fixed tuple sample)
    o, term = ds_obs, dsd["terminals"]
    ends = np.where(term)[0]
    rng = np.random.default_rng(4242)
    idx = rng.integers(0, len(o) - 1, 50000)
    fin = ends[np.searchsorted(ends, idx)]
    gi = np.round(np.minimum(idx + 1, fin) * (u_ := rng.random(len(idx))) + fin * (1 - u_)).astype(int)
    wi = np.minimum(idx + 25, gi)
    step_n = np.linalg.norm(ds_xy[1:] - ds_xy[:-1], axis=1)
    jump = np.concatenate([(step_n > 1.0) & ~term[:-1], [False]])
    cs = np.concatenate([[0], np.cumsum(jump)])
    has_jump = (cs[wi] - cs[idx]) > 0
    Vs = np.concatenate([np.asarray(Vf(o[idx[i:i + 5000]], o[gi[i:i + 5000]])) for i in range(0, len(idx), 5000)])
    Vw = np.concatenate([np.asarray(Vf(o[wi[i:i + 5000]], o[gi[i:i + 5000]])) for i in range(0, len(idx), 5000)])
    w = np.minimum(np.exp(BETA * (Vw - Vs)), CLIP)
    ds_row = dict(**tag, n_tuples=len(idx), n_with_jump=int(has_jump.sum()),
                  mean_w_jump=float(w[has_jump].mean()), mean_w_nojump=float(w[~has_jump].mean()),
                  clip_frac_jump=float((w[has_jump] >= CLIP).mean()), clip_frac_nojump=float((w[~has_jump] >= CLIP).mean()),
                  mean_adv_jump=float((Vw - Vs)[has_jump].mean()), mean_adv_nojump=float((Vw - Vs)[~has_jump].mean()),
                  weight_share_jump=float(w[has_jump].sum() / w.sum()))
    name = f"{flags['mode']}_seed{flags['seed']}_step{a.step}"
    import pandas as pd
    pd.DataFrame(cand_rows).to_csv(os.path.join(a.out, f"candidates_{name}.csv"), index=False)
    pd.DataFrame(ep_rows).to_csv(os.path.join(a.out, f"episodes_{name}.csv"), index=False)
    pd.DataFrame([ds_row]).to_csv(os.path.join(a.out, f"dataset_awr_{name}.csv"), index=False)
    E = pd.DataFrame(ep_rows)
    print(E.groupby("task")[["success", "steps", "approached_entrance", "teleported", "detour_progress"]].mean())
    print(pd.DataFrame(cand_rows)[["task", "entrance", "V_s0", "V_R", "V_D", "gap_R_minus_D", "awr_w_R", "awr_w_D",
                                   "high_cos_R", "high_cos_D"]].to_string())
    print(ds_row)


if __name__ == "__main__":
    main()
