"""Stochastic-teleport MDP with a configurable failure length (all step counts from S).

    S -> D -> d1..d4 -> G                    detour: 6 steps
    S -> R -> G                              teleport success (prob p): 2 steps
    S -> R -> f1 .. f_{L_fail-2} -> G        teleport failure (prob 1-p): L_fail steps
reward -1 per transition, gamma = 1, V(G,G) = 0. The original mdp.py is the special case L_fail = 12.
"""
from __future__ import annotations

import numpy as np

CONDITIONS = {                      # name: (p, L_fail)
    "main_p033_L10": (0.33, 10),
    "ctrl_p033_L12": (0.33, 12),
    "fav_p080_L10": (0.80, 10),
}


class TeleportMDP:
    def __init__(self, p: float, L_fail: int):
        assert L_fail >= 3
        self.p, self.L_fail = p, L_fail
        n_det, n_fail = 4, L_fail - 2
        self.names = (["S", "D"] + [f"d{i+1}" for i in range(n_det)] + ["R"]
                      + [f"f{i+1}" for i in range(n_fail)] + ["G"])
        ix = {n: i for i, n in enumerate(self.names)}
        self.ix = ix
        self.S, self.D, self.R, self.G = ix["S"], ix["D"], ix["R"], ix["G"]
        self.n = len(self.names)
        self.DETOUR_PATH = [self.S, self.D] + [ix[f"d{i+1}"] for i in range(n_det)] + [self.G]
        self.SUCCESS_PATH = [self.S, self.R, self.G]
        self.FAIL_PATH = [self.S, self.R] + [ix[f"f{i+1}"] for i in range(n_fail)] + [self.G]
        assert len(self.DETOUR_PATH) - 1 == 6 and len(self.SUCCESS_PATH) - 1 == 2
        assert len(self.FAIL_PATH) - 1 == L_fail
        self.deterministic = self.DETOUR_PATH[1:-1] + self.FAIL_PATH[2:-1]   # D, d*, f*

    def successors(self, s):
        if s == self.S:
            return [(0.5, self.D), (0.5, self.R)]
        if s == self.R:
            return [(self.p, self.G), (1 - self.p, self.FAIL_PATH[2] if self.L_fail > 2 else self.G)]
        for path in (self.DETOUR_PATH, self.FAIL_PATH):
            if s in path[1:-1]:
                return [(1.0, path[path.index(s) + 1])]
        raise ValueError(s)

    def make_dataset(self, n_per_route: int, seed: int):
        """Equal trajectories per route; exactly round(p * n) teleport successes. Seed only shuffles the order."""
        n_succ = int(round(self.p * n_per_route))
        assert abs(n_succ - self.p * n_per_route) < 1e-9, "p * n_per_route must be an integer"
        rng = np.random.default_rng(seed)
        trajs = ([self.DETOUR_PATH] * n_per_route + [self.SUCCESS_PATH] * n_succ
                 + [self.FAIL_PATH] * (n_per_route - n_succ))
        trans = [(a, -1.0, b, float(b == self.G)) for i in rng.permutation(len(trajs))
                 for a, b in zip(trajs[i][:-1], trajs[i][1:])]
        arr = np.array(trans)
        return dict(s=arr[:, 0].astype(np.int64), r=arr[:, 1].astype(np.float32),
                    s_next=arr[:, 2].astype(np.int64), done=arr[:, 3].astype(np.float32))

    def make_heldout(self, n_per_route: int, seed: int):
        """Held-out transitions with Bernoulli(p) teleport outcomes."""
        rng = np.random.default_rng(seed)
        succ = rng.random(n_per_route) < self.p
        trajs = [self.DETOUR_PATH] * n_per_route + [self.SUCCESS_PATH if o else self.FAIL_PATH for o in succ]
        trans = [(a, -1.0, b, float(b == self.G)) for t in trajs for a, b in zip(t[:-1], t[1:])]
        arr = np.array(trans)
        return dict(s=arr[:, 0].astype(np.int64), r=arr[:, 1].astype(np.float32),
                    s_next=arr[:, 2].astype(np.int64), done=arr[:, 3].astype(np.float32))

    def expectile_fixed_point(self, tau: float) -> np.ndarray:
        V = np.zeros(self.n)
        for _ in range(self.n + 2):
            newV = V.copy()
            for s in range(self.n):
                if s == self.G:
                    continue
                succ = self.successors(s)
                vals = np.array([-1.0 + (0.0 if s2 == self.G else V[s2]) for _, s2 in succ])
                pr = np.array([q for q, _ in succ])
                lo, hi = vals.min(), vals.max()
                for _ in range(200):
                    m = 0.5 * (lo + hi)
                    w = np.where(vals - m >= 0, tau, 1 - tau)
                    lo, hi = (m, hi) if (pr * w * (vals - m)).sum() > 0 else (lo, m)
                newV[s] = 0.5 * (lo + hi)
            V = newV
        return V

    def arrival_time(self, route: str) -> float:
        return 6.0 if route == "D" else 2.0 * self.p + self.L_fail * (1 - self.p)


def closed_form(p, L_fail, tau=0.7):
    """Independent of TeleportMDP: two-point targets at R are a = -1 (prob p) and b = -(L_fail - 1) (prob 1-p).
    True V(R) = p a + (1-p) b; tau-expectile of two points (a > m > b): m = (tau p a + (1-tau)(1-p) b) /
    (tau p + (1-tau)(1-p)). V(D) = -5."""
    a, b = -1.0, -(L_fail - 1.0)
    vr_true = p * a + (1 - p) * b
    vr_exp = (tau * p * a + (1 - tau) * (1 - p) * b) / (tau * p + (1 - tau) * (1 - p))
    return dict(gap_true=vr_true + 5.0, gap_expectile=vr_exp + 5.0, V_R_true=vr_true, V_R_expectile=vr_exp)


if __name__ == "__main__":
    for name, (p, L) in CONDITIONS.items():
        m = TeleportMDP(p, L)
        Vt, Ve = m.expectile_fixed_point(0.5), m.expectile_fixed_point(0.7)
        cf = closed_form(p, L)
        g_t, g_e = Vt[m.R] - Vt[m.D], Ve[m.R] - Ve[m.D]
        print(f"{name}: n_states={m.n}  DP gap_true={g_t:+.4f} gap_exp={g_e:+.4f} | closed form "
              f"{cf['gap_true']:+.4f} {cf['gap_expectile']:+.4f} | T_R={m.arrival_time('R'):.2f} T_D=6")
        assert abs(g_t - cf["gap_true"]) < 1e-9 and abs(g_e - cf["gap_expectile"]) < 1e-6
        ds = m.make_dataset(100, 0)
        nRG = int(((ds["s"] == m.R) & (ds["s_next"] == m.G)).sum())
        nR = int((ds["s"] == m.R).sum())
        nSD = int(((ds["s"] == m.S) & (ds["s_next"] == m.D)).sum())
        assert nRG == round(100 * p) and nR == 100 and nSD == 100
        # deterministic states: true value == expectile fixed point
        assert np.allclose(Vt[m.deterministic], Ve[m.deterministic])
    # The original MDP is the L_fail = 12 special case.
    import mdp as old
    m = TeleportMDP(0.45, 12)
    assert np.allclose(m.expectile_fixed_point(0.7), old.expectile_fixed_point(0.45, 0.7))
    print("analytic checks passed (DP == closed form; dataset counts; L_fail=12 matches mdp.py)")
