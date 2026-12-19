"""Build the teleport / preservation probes for an OGBench teleport task from the offline data only.

Teleport events: consecutive observations (same episode) with ||xy_{t+1} - xy_t|| > JUMP_THR. The normal step size
is <= ~0.3 (99.9% quantile 2.37 is already a jump), so the threshold is not delicate.
  * teleport probe  = the observation right BEFORE each jump (o_t)
  * entrance clusters = single-linkage clusters of pre-jump xy (link distance CLUSTER_LINK); exits likewise on o_{t+1}
  * portal coordinates from ogbench/locomaze/maze.py are used ONLY to validate the detection
  * preservation probe = observations whose episode window [t - W, t + W] contains no jump (normal path states)
  * goal pool = uniform random dataset observations (separate RNG); each probe step uses the SAME goals for the
    teleport and preservation pairs.

Usage: python probes.py --env pointmaze-teleport-navigate-v0 --out probes/pointmaze
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import ogbench

DATA_TMPL = os.path.expanduser("~/.ogbench/data/{env}.npz")
JUMP_THR = 1.0
CLUSTER_LINK = 3.0
WINDOW = 25                       # = HIQL subgoal_steps
N_GOAL_POOL = 20000
POOL_SEED = 12345
# ground truth used only for validation (maze.py: teleport_in_ijs / teleport_out_ijs, ij_to_xy with unit 4, offset 4)
TRUE_IN_IJ = [(4, 6), (5, 1)]
TRUE_OUT_IJ = [(1, 7), (6, 1), (6, 10)]
TRIGGER_RADIUS = 1.5


def ij_to_xy(ij):
    i, j = ij
    return np.array([j * 4.0 - 4.0, i * 4.0 - 4.0])


def single_linkage(x, link):
    lab = -np.ones(len(x), int)
    c = 0
    for i in range(len(x)):
        if lab[i] >= 0:
            continue
        stack = [i]
        lab[i] = c
        while stack:
            k = stack.pop()
            nb = np.where((lab < 0) & (np.linalg.norm(x - x[k], axis=1) < link))[0]
            lab[nb] = c
            stack.extend(nb.tolist())
        c += 1
    return lab


def build(env="pointmaze-teleport-navigate-v0"):
    DATA = DATA_TMPL.format(env=env)
    if not os.path.exists(DATA):
        ogbench.download_datasets([env], os.path.dirname(DATA))
    d = np.load(DATA)
    o, term = d["observations"], d["terminals"]
    xy = o[:, :2]                                         # (x, y) are the first two observation dims
    n = len(o)
    step = np.linalg.norm(xy[1:] - xy[:-1], axis=1)
    same_ep = ~term[:-1]
    jump = same_ep & (step > JUMP_THR)
    jt = np.where(jump)[0]                                 # o[jt] pre-jump, o[jt+1] post-jump
    pre, post = xy[jt], xy[jt + 1]                         # xy for detection / clustering
    lab_in = single_linkage(pre, CLUSTER_LINK)
    lab_out = single_linkage(post, CLUSTER_LINK)
    in_cent = np.array([pre[lab_in == c].mean(0) for c in range(lab_in.max() + 1)])
    out_cent = np.array([post[lab_out == c].mean(0) for c in range(lab_out.max() + 1)])
    # entrance x exit table
    table = np.zeros((len(in_cent), len(out_cent)), int)
    for a, b in zip(lab_in, lab_out):
        table[a, b] += 1
    # validation against the portal coordinates
    tin = np.array([ij_to_xy(ij) for ij in TRUE_IN_IJ])
    tout = np.array([ij_to_xy(ij) for ij in TRUE_OUT_IJ])
    d_pre = np.linalg.norm(pre[:, None] - tin[None], axis=2).min(1)
    d_post = np.linalg.norm(post[:, None] - tout[None], axis=2).min(1)
    # preservation: no jump within +-WINDOW in the same episode
    ep_id = np.concatenate([[0], np.cumsum(term[:-1])])
    jump_mask = np.zeros(n, bool)
    jump_mask[jt] = True
    jump_mask[jt + 1] = True
    cs = np.concatenate([[0], np.cumsum(jump_mask)])
    lo = np.clip(np.arange(n) - WINDOW, 0, n - 1)
    hi = np.clip(np.arange(n) + WINDOW, 0, n - 1)
    no_jump = (cs[hi + 1] - cs[lo]) == 0
    same_window_ep = (ep_id[lo] == ep_id[np.arange(n)]) & (ep_id[hi] == ep_id[np.arange(n)])
    keep = no_jump & same_window_ep
    pres_idx = np.where(keep)[0]
    rng = np.random.default_rng(POOL_SEED)
    goal_idx = rng.choice(n, N_GOAL_POOL, replace=False)
    # fixed held-out diagnostic sets (not used for training directions)
    diag_rng = np.random.default_rng(POOL_SEED + 1)
    diag_tp = diag_rng.choice(len(jt), 256, replace=len(jt) < 256)
    diag_pp = diag_rng.choice(pres_idx, 256, replace=False)
    diag_g = diag_rng.choice(n, 256, replace=False)
    report = dict(
        dataset=DATA, n_transitions=int(n), jump_threshold=JUMP_THR, n_jumps=int(len(jt)),
        normal_step_quantiles={q: float(np.quantile(step[same_ep & ~jump], q)) for q in (0.5, 0.99, 1.0)},
        jump_size_min=float(step[jt].min()), jump_size_max=float(step[jt].max()),
        entrance_clusters=[dict(centroid=c.tolist(), n=int((lab_in == k).sum())) for k, c in enumerate(in_cent)],
        exit_clusters=[dict(centroid=c.tolist(), n=int((lab_out == k).sum())) for k, c in enumerate(out_cent)],
        entrance_by_exit_counts=table.tolist(),
        distinct_exits_per_entrance=[int((r > 0).sum()) for r in table],
        validation=dict(true_in_xy=tin.tolist(), true_out_xy=tout.tolist(),
                        max_pre_jump_dist_to_true_entrance=float(d_pre.max()),
                        frac_pre_within_trigger_radius=float((d_pre <= TRIGGER_RADIUS + 0.35).mean()),
                        max_post_jump_dist_to_true_exit=float(d_post.max()),
                        entrance_centroid_to_true=[float(np.linalg.norm(tin - c, axis=1).min()) for c in in_cent],
                        exit_centroid_to_true=[float(np.linalg.norm(tout - c, axis=1).min()) for c in out_cent]),
        n_preservation_pool=int(len(pres_idx)), preservation_window=WINDOW, n_goal_pool=N_GOAL_POOL,
        pool_seed=POOL_SEED, n_diag=256,
    )
    arrays = dict(tp_obs=o[jt].astype(np.float32), tp_xy=pre.astype(np.float32), tp_post=post.astype(np.float32), tp_idx=jt, tp_entrance=lab_in,
                  tp_exit=lab_out, pp_obs=o[pres_idx].astype(np.float32), pp_xy=xy[pres_idx].astype(np.float32), pp_idx=pres_idx,
                  goal_obs=o[goal_idx].astype(np.float32), goal_idx=goal_idx,
                  diag_tp_obs=o[jt][diag_tp].astype(np.float32), diag_pp_obs=o[diag_pp].astype(np.float32),
                  diag_goal_obs=o[diag_g].astype(np.float32), entrance_centroids=in_cent, exit_centroids=out_cent)
    return report, arrays


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--env", default="pointmaze-teleport-navigate-v0")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rep, arr = build(a.env)
    np.savez(os.path.join(a.out, "probes.npz"), **arr)
    with open(os.path.join(a.out, "probe_report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))
