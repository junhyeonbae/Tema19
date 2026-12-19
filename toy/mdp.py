"""Stochastic-shortcut toy MDP, offline dataset, and analytic reference values.

State layout (all transitions are real one-step transitions, reward -1 each, gamma = 1):

    S --a0--> D -> d1 -> d2 -> d3 -> d4 -> G             detour:   1 + 5  = 6 steps
    S --a1--> R --p-----------------------> G            shortcut success: 1 + 1 = 2 steps
              R --(1-p)--> f1 -> ... -> f10 -> G         shortcut failure: 1 + 11 = 12 steps

V(G, G) = 0 (terminal). Single fixed goal G.
"""
from __future__ import annotations

import numpy as np

DETOUR_LEN_AFTER_D = 5     # D -> G
FAIL_LEN_AFTER_R = 11      # R -> f1 ... f10 -> G
N_DETOUR_MID = DETOUR_LEN_AFTER_D - 1   # d1..d4
N_FAIL_MID = FAIL_LEN_AFTER_R - 1       # f1..f10

# ---- state indices ----
S = 0
D = 1
DETOUR = list(range(2, 2 + N_DETOUR_MID))                       # d1..d4
R = 2 + N_DETOUR_MID
FAIL = list(range(R + 1, R + 1 + N_FAIL_MID))                   # f1..f10
G = R + 1 + N_FAIL_MID
N_STATES = G + 1

STATE_NAMES = (["S", "D"] + [f"d{i+1}" for i in range(N_DETOUR_MID)] + ["R"]
               + [f"f{i+1}" for i in range(N_FAIL_MID)] + ["G"])

DETOUR_PATH = [S, D] + DETOUR + [G]          # 6 transitions
SUCCESS_PATH = [S, R, G]                     # 2 transitions
FAIL_PATH = [S, R] + FAIL + [G]              # 12 transitions
assert len(DETOUR_PATH) - 1 == 6
assert len(SUCCESS_PATH) - 1 == 2
assert len(FAIL_PATH) - 1 == 12


def successors(s: int, p: float):
    """Population next-state distribution under the 50:50 behavior policy: list of (prob, s_next)."""
    if s == S:
        return [(0.5, D), (0.5, R)]
    if s == R:
        return [(p, G), (1.0 - p, FAIL[0])]
    for path in (DETOUR_PATH, FAIL_PATH):
        if s in path[1:-1]:
            return [(1.0, path[path.index(s) + 1])]
    raise ValueError(f"no successors for state {s}")


# ---------------------------------------------------------------- dataset
def path_transitions(path):
    """(s, r, s_next, done) for each consecutive pair in a state path."""
    return [(a, -1.0, b, float(b == G)) for a, b in zip(path[:-1], path[1:])]


def make_dataset(p: float, n_per_route: int, seed: int, fixed_counts: bool = True):
    """Offline dataset of transitions.

    fixed_counts=True (training): exactly n_per_route detour and n_per_route shortcut trajectories, of which
    round(p * n_per_route) succeed. Content depends only on (p, n_per_route); seed only shuffles order.
    fixed_counts=False (held-out): each shortcut outcome is Bernoulli(p) with the given seed.
    Returns dict of numpy arrays: s, r, s_next, done.
    """
    rng = np.random.default_rng(seed)
    if fixed_counts:
        n_succ = int(round(p * n_per_route))
        if abs(n_succ - p * n_per_route) > 1e-9:
            raise ValueError(f"p * n_per_route = {p * n_per_route} is not an integer; pick n_per_route accordingly")
        outcomes = [True] * n_succ + [False] * (n_per_route - n_succ)
    else:
        outcomes = list(rng.random(n_per_route) < p)
    trajs = [DETOUR_PATH] * n_per_route + [SUCCESS_PATH if o else FAIL_PATH for o in outcomes]
    order = rng.permutation(len(trajs))
    trans = [t for i in order for t in path_transitions(trajs[i])]
    arr = np.array(trans, dtype=np.float64)
    return dict(s=arr[:, 0].astype(np.int64), r=arr[:, 1].astype(np.float32),
                s_next=arr[:, 2].astype(np.int64), done=arr[:, 3].astype(np.float32))


# ---------------------------------------------------------------- analytic references
def expectile(values, probs, tau: float) -> float:
    """tau-expectile m of a discrete distribution: sum_i w_i(x_i - m) = 0, w = tau if x_i >= m else 1 - tau."""
    values, probs = np.asarray(values, float), np.asarray(probs, float)
    lo, hi = values.min(), values.max()
    for _ in range(200):  # bisection; the residual is monotone decreasing in m
        m = 0.5 * (lo + hi)
        d = values - m
        w = np.where(d >= 0, tau, 1.0 - tau)
        if (probs * w * d).sum() > 0:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


def expectile_fixed_point(p: float, tau: float) -> np.ndarray:
    """Fixed point of the expectile Bellman operator V(s) = E^tau_{s'}[-1 + (1 - done) V(s')], V(G) = 0.

    Computed by repeated backups (the graph is acyclic, so it converges exactly in <= path-length sweeps).
    tau = 0.5 gives the true expected value under the behavior policy.
    """
    V = np.zeros(N_STATES)
    for _ in range(N_STATES + 2):
        newV = V.copy()
        for s in range(N_STATES):
            if s == G:
                continue
            succ = successors(s, p)
            vals = [-1.0 + (0.0 if s2 == G else V[s2]) for _, s2 in succ]
            newV[s] = expectile(vals, [q for q, _ in succ], tau)
        V = newV
    return V


def expected_arrival_time(route: str, p: float) -> float:
    """Expected number of steps from S to G when committing to a route at S."""
    return 6.0 if route == "detour" else 2.0 * p + 12.0 * (1.0 - p)


def analytic_summary(p: float, tau: float = 0.7):
    V_true = expectile_fixed_point(p, 0.5)
    V_exp = expectile_fixed_point(p, tau)
    return dict(
        p=p,
        V_R_true=V_true[R], V_D_true=V_true[D], gap_true=V_true[R] - V_true[D],
        V_R_expectile=V_exp[R], V_D_expectile=V_exp[D], gap_expectile=V_exp[R] - V_exp[D],
        shortcut_steps_expectile=1.0 - V_exp[R],
        T_shortcut=expected_arrival_time("shortcut", p), T_detour=expected_arrival_time("detour", p),
    )


# ---------------------------------------------------------------- evaluation rollouts
def rollout(route: str, p: float, n_episodes: int, seed: int):
    """Roll out the fixed route-commitment policy in the true MDP. Returns array of arrival times."""
    rng = np.random.default_rng(seed)
    if route == "detour":
        return np.full(n_episodes, len(DETOUR_PATH) - 1, dtype=float)
    succ = rng.random(n_episodes) < p
    return np.where(succ, len(SUCCESS_PATH) - 1, len(FAIL_PATH) - 1).astype(float)


if __name__ == "__main__":
    # Independent sanity check of the analytic references (no learning code involved).
    print(f"{N_STATES} states: {STATE_NAMES}")
    for p in (0.20, 0.45, 0.80):
        a = analytic_summary(p)
        print(f"p={p:.2f}  true: V(R)={a['V_R_true']:.4f} V(D)={a['V_D_true']:.4f} gap={a['gap_true']:+.4f} | "
              f"tau=0.7 expectile: V(R)={a['V_R_expectile']:.4f} V(D)={a['V_D_expectile']:.4f} "
              f"gap={a['gap_expectile']:+.4f} (shortcut ~ {a['shortcut_steps_expectile']:.4f} steps) | "
              f"T_shortcut={a['T_shortcut']:.2f} T_detour={a['T_detour']:.2f}")
    a = analytic_summary(0.45)
    assert abs(a["gap_true"] - (-1.5)) < 1e-9
    assert abs(a["T_shortcut"] - 7.5) < 1e-9
    assert abs(a["gap_expectile"] - 0.5625) < 1e-6
    ds = make_dataset(0.45, 20, seed=0)
    n_RG = int(((ds["s"] == R) & (ds["s_next"] == G)).sum())
    n_Rf = int(((ds["s"] == R) & (ds["s_next"] == FAIL[0])).sum())
    assert (n_RG, n_Rf) == (9, 11), (n_RG, n_Rf)
    print(f"dataset p=0.45, 20/route: {len(ds['s'])} transitions, R->G {n_RG}, R->f1 {n_Rf}")
    print("analytic checks passed")
