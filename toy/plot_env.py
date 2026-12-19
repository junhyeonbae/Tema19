"""Diagram of the stochastic-shortcut MDP (left) and why the tau=0.7 expectile flips the route at p=0.45 (right)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

import mdp

p = float(sys.argv[1]) if len(sys.argv) > 1 else 0.45
out = sys.argv[2] if len(sys.argv) > 2 else "results/env_diagram.png"

TEXT, TEXT2 = "#191919", "#666666"
BLUE, ORANGE, SURF = "#257de0", "#f47230", "#ffffff"   # detour = slot 1, shortcut = slot 2
V_true = mdp.expectile_fixed_point(p, 0.5)
V_exp = mdp.expectile_fixed_point(p, 0.7)
n = 20
n_succ = int(round(p * n))

pos = {"S": (0, 0), "D": (1.2, 1.3), "R": (1.2, -1.3), "G": (8.0, 0)}
for i in range(4):
    pos[f"d{i+1}"] = (2.4 + 1.25 * i, 1.3)
for i in range(10):
    pos[f"f{i+1}"] = (1.7 + 0.62 * i, -2.7)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw=dict(width_ratios=[1.75, 1]))
ax.set_xlim(-0.7, 8.8); ax.set_ylim(-3.6, 2.5); ax.set_aspect("equal"); ax.axis("off")


BIG = ("S", "D", "R", "G")


def radius(k):
    return 0.36 if k in BIG else 0.22


def arrow(a, b, color, ls="-", rad=0.0, lw=1.8):
    (x0, y0), (x1, y1) = pos[a], pos[b]
    L = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    pad = 0.04
    start = (x0 + ux * (radius(a) + pad), y0 + uy * (radius(a) + pad))
    end = (x1 - ux * (radius(b) + pad), y1 - uy * (radius(b) + pad))
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13, color=color, lw=lw,
                                 linestyle=ls, shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}",
                                 zorder=2))


def node(name, color, big=False):
    r = 0.36 if big else 0.22
    ax.add_patch(plt.Circle(pos[name], r, facecolor=SURF, edgecolor=color, lw=2.2 if big else 1.5, zorder=3))
    ax.text(*pos[name], name, ha="center", va="center", fontsize=11 if big else 7.5, color=TEXT, zorder=4,
            fontweight="bold" if big else "normal")


# edges
arrow("S", "D", BLUE)
path = ["D"] + [f"d{i+1}" for i in range(4)] + ["G"]
for a, b in zip(path[:-1], path[1:]):
    arrow(a, b, BLUE)
arrow("S", "R", ORANGE)
arrow("R", "G", ORANGE, lw=2.4)
fpath = ["R"] + [f"f{i+1}" for i in range(10)] + ["G"]
for a, b in zip(fpath[:-1], fpath[1:]):
    arrow(a, b, ORANGE, ls=(0, (3, 2)), rad=0.25 if b == "G" else 0.0, lw=1.4)

# nodes
for k in pos:
    big = k in ("S", "R", "D", "G")
    color = TEXT if k in ("S", "G") else (BLUE if k[0] in "dD" else ORANGE)
    node(k, color, big)

# route annotations
ax.text(4.3, 2.05, f"Detour: S→D→d1…d4→G  = 6 steps (deterministic)", color=BLUE, fontsize=10, ha="center")
ax.text(4.3, -0.22, f"success, prob p = {p:.2f}:  S→R→G = 2 steps", color=ORANGE, fontsize=10, ha="center",
        rotation=8.5)
ax.text(5.0, -3.35, f"failure, prob 1−p = {1-p:.2f}:  S→R→f1…f10→G = 12 steps", color=ORANGE, fontsize=10,
        ha="center")
ax.text(-0.25, 0.55, "fork\n(50:50 in data)", color=TEXT2, fontsize=8.5, ha="center", va="bottom")
ax.text(8.0, 0.5, "goal\nV(G,G)=0", color=TEXT2, fontsize=8.5, ha="center", va="bottom")

# value tags at the two entrances
ax.text(1.2, 1.75, f"V(D)= {V_true[mdp.D]:.1f}", color=BLUE, fontsize=9, ha="center", va="bottom",
        fontweight="bold")
ax.text(0.35, -1.95, f"V(R): true {V_true[mdp.R]:.2f}\n        τ=0.7  {V_exp[mdp.R]:.2f}", color=ORANGE,
        fontsize=9, ha="center", va="top", fontweight="bold")
ax.set_title(f"Toy MDP (p = {p:.2f}): reward −1 per step, γ = 1, single goal G.  Policy: shortcut iff V(R) > V(D)",
             loc="left", fontsize=11, color=TEXT)
ax.text(-0.6, -3.6, f"Offline data per seed: {n} detour trajectories + {n} shortcut trajectories "
        f"({n_succ} succeed, {n - n_succ} fail; counts fixed), shared by all methods",
        fontsize=8.5, color=TEXT2)

# ---- right: TD targets at R and their statistics
vals = [-1.0, -1.0 + V_true[mdp.FAIL[0]]]     # success: -1 + V(G)=-1; failure: -1 + V(f1)
probs = [p, 1 - p]
bx.vlines(vals, 0, probs, color=ORANGE, lw=6)
for v, q, lab in zip(vals, probs, ["success\n−1 + V(G)", "failure\n−1 + V(f1)"]):
    bx.text(v, q + 0.03, f"{lab}\nprob {q:.2f}", ha="center", va="bottom", fontsize=9, color=TEXT)
lines = [(V_true[mdp.R], TEXT, "-", f"mean (τ=0.5)  {V_true[mdp.R]:.2f}"),
         (V_exp[mdp.R], ORANGE, (0, (4, 3)), f"τ=0.7 expectile  {V_exp[mdp.R]:.2f}"),
         (V_true[mdp.D], BLUE, (0, (1, 2)), f"V(D) = {V_true[mdp.D]:.1f}  (detour)")]
for x, c, ls, lab in lines:
    bx.axvline(x, color=c, ls=ls, lw=2, label=lab)
bx.annotate("", xy=(V_exp[mdp.R], 1.0), xytext=(V_true[mdp.R], 1.0),
            arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1.2))
bx.text(V_exp[mdp.R] + 0.25, 1.0, "expectile optimism +%.2f\n→ V(R) passes V(D)" % (V_exp[mdp.R] - V_true[mdp.R]),
        ha="left", va="center", fontsize=8.5, color=TEXT2)
bx.set_xlim(-12.5, 0.5); bx.set_ylim(0, 1.15)
bx.set_xlabel("TD target y = r + V(s′) at state R")
bx.set_ylabel("probability in dataset")
bx.spines[["top", "right"]].set_visible(False)
bx.legend(loc="upper left", fontsize=8.5, frameon=False, bbox_to_anchor=(0.0, 0.78))
gap_t, gap_e = V_true[mdp.R] - V_true[mdp.D], V_exp[mdp.R] - V_exp[mdp.D]
bx.set_title(f"Why expectile flips the choice: gap {gap_t:+.2f} → {gap_e:+.4f}", loc="left", fontsize=11,
             color=TEXT)

fig.tight_layout()
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=160)
print("wrote", out)
