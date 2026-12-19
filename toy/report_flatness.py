"""Summary tables + Fig.7-style 3D surfaces for results/directional/flatness."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

d = sys.argv[1] if len(sys.argv) > 1 else "results/directional/flatness"
df = pd.read_csv(os.path.join(d, "flatness_runs.csv"))
pr = pd.read_csv(os.path.join(d, "paired_up_vs_baselines.csv"))
S = np.load(os.path.join(d, "surface_seed0.npz"))
out = []


def emit(title, t):
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.4g}".format):
        s = f"### {title}\n\n```\n{t.to_string()}\n```\n"
    print(s)
    out.append(s)


cols = ["gap", "route", "L0", "grad_norm", "onestep_rho0p05", "lambda_max", "lanczos_s0_min", "dR_curv_hvp",
        "dR_curv_fd_0.0001", "dR_curv_fd_0.001", "dR_curv_fd_0.01", "dR_curv_fd_0.05", "dR_curv_over_lambda_max",
        "norm_grad_V_R", "cos_dR_grad"]
emit("Per seed (p=0.45, tau=0.7, clean final parameters, common frozen TD loss, float64)",
     df.set_index(["method", "seed"])[cols])
emit("Mean ± std over 5 seeds", df.groupby("method")[[c for c in cols if c != "route"]].agg(["mean", "std"]).T)
emit("Lanczos convergence diagnostics", df.set_index(["method", "seed"])[
    ["lanczos_s0_m20_top", "lanczos_s0_m80_top", "lanczos_s1_m80_top", "lanczos_s0_m80_resid",
     "lambda_max_start_spread", "lanczos_s0_m80_iters", "lanczos_s0_top3"]])

for base in ("adam", "sam"):
    t = pr[(pr.comparison == f"up_vs_{base}") & pr.metric.isin(["lambda_max", "dR_curv_hvp", "onestep_rho0p05",
                                                                  "L0", "grad_norm", "gap"])]
    emit(f"Upward vs {base}, paired by seed (pct only when baseline > 1e-3)",
         t.pivot_table(index=["metric", "seed"], values=["up", "base", "diff", "pct_change"], sort=False)
         [["up", "base", "diff", "pct_change"]])
    agg = t.groupby("metric", sort=False).agg(up_mean=("up", "mean"), base_mean=("base", "mean"),
                                              diff_mean=("diff", "mean"), diff_min=("diff", "min"),
                                              diff_max=("diff", "max"), pct_mean=("pct_change", "mean"),
                                              n_up_larger=("diff", lambda x: int((x > 0).sum())))
    emit(f"Upward vs {base}: paired summary (5 seeds)", agg)

with open(os.path.join(d, "summary_tables.md"), "w") as fh:
    fh.write("\n".join(out))

# ---------------------------------------------------------------- Fig. 7-style 3D surfaces (seed 0)
TEXT, TEXT2 = "#191919", "#666666"
BLUE, ORANGE = "#257de0", "#f47230"     # detour, shortcut (same as env diagram)
cmap = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#257de0", "#1757ac", "#0e3d7e"])
names = {"adam": "Expectile + Adam", "sam": "Expectile + SAM (ρ=0.05)", "up": "Expectile + Upward (ρ=0.05)"}
al = S["alphas"]
A, B = np.meshgrid(al, al, indexing="ij")
zmax = max(S[f"{m}_dL"].max() for m in names)
zmin = min(S[f"{m}_dL"].min() for m in names)
row0 = df[df.seed == 0].set_index("method")

fig = plt.figure(figsize=(16, 10.5))
for c, m in enumerate(names):
    ax = fig.add_subplot(2, 3, 1 + c, projection="3d")
    ax.plot_surface(A, B, S[f"{m}_dL"], cmap=cmap, vmin=0, vmax=zmax, linewidth=0, antialiased=True, alpha=0.95,
                    rcount=41, ccount=41)
    ax.set_zlim(min(zmin, 0), zmax)
    ax.set_xlabel("α (d1)"); ax.set_ylabel("β (d2)"); ax.set_zlabel("L(θ+αd1+βd2) − L(θ)")
    r = row0.loc[m]
    ax.set_title(f"{names[m]}\nL(θ) = {S[f'{m}_L0']:.3f},  λ_max = {r.lambda_max:.1f},  "
                 f"d_RᵀHd_R = {r.dR_curv_hvp:.1f}", fontsize=10, color=TEXT)
    ax.view_init(elev=28, azim=-55)

    ax.scatter([0], [0], [0], s=60, color="white", edgecolor=TEXT, linewidth=1.5, depthshade=False, zorder=10)

    bx = fig.add_subplot(2, 3, 4 + c, projection="3d")
    ret, gap = S[f"{m}_ret"], S[f"{m}_gap"]
    det = np.where(gap <= 0, -6.0, np.nan)          # plateaus drawn separately: no interpolated walls
    sc = np.where(gap > 0, -7.5, np.nan)
    bx.plot_surface(A, B, det, color=BLUE, linewidth=0, antialiased=False, shade=False, alpha=0.9)
    bx.plot_surface(A, B, sc, color=ORANGE, linewidth=0, antialiased=False, shade=False, alpha=0.9)
    for z in (-7.5, -6.0):
        bx.contour(A, B, gap, levels=[0], zdir="z", offset=z, colors=TEXT, linewidths=1.6)
    i0 = len(al) // 2
    r0 = ret[i0, i0]
    bx.plot([0, 0], [0, 0], [-7.5, -5.6], color=TEXT, lw=1.2, ls=(0, (2, 2)))
    bx.scatter([0], [0], [r0], s=90, color="white", edgecolor=TEXT, linewidth=2, depthshade=False, zorder=10)
    frac_sc = float((gap > 0).mean())
    bx.set_zlim(-7.6, -5.6)
    bx.set_zticks([-7.5, -6.0])
    bx.set_xlabel("α (d1)"); bx.set_ylabel("β (d2)"); bx.set_zlabel("expected return of chosen route")
    bx.set_title(f"origin: {'shortcut' if r0 < -7 else 'detour'} (gap {gap[i0, i0]:+.3f});  "
                 f"shortcut on {100 * frac_sc:.0f}% of grid", fontsize=10, color=TEXT)
    bx.view_init(elev=38, azim=-60)

fig.legend(handles=[Patch(color=BLUE, label="detour chosen (return −6, correct at p=0.45)"),
                    Patch(color=ORANGE, label="shortcut chosen (return −7.5)"),
                    Line2D([], [], color=TEXT, lw=1.6, label="gap = 0 boundary (drawn at both levels)"),
                    Line2D([], [], marker="o", ls="", mfc="white", mec=TEXT, label="origin (trained θ, dashed stem)")],
           loc="lower center", ncol=4, frameon=False, fontsize=9.5)
fig.suptitle("p = 0.45, seed 0: frozen expectile TD loss (top) and chosen-route return (bottom) on θ + αd1 + βd2  "
             f"(d1, d2: shared random orthonormal directions, α, β ∈ [{al[0]:g}, {al[-1]:g}], 41×41)",
             x=0.01, ha="left", fontsize=11.5, color=TEXT)
fig.text(0.01, 0.945, "Random plane = one 2D slice of a ~68k-dim parameter space; flatness conclusions rest on the "
         "5-seed λ_max and d_R curvature, not on this picture.", fontsize=9.5, color=TEXT2)
fig.tight_layout(rect=(0, 0.04, 1, 0.94))
fig.savefig(os.path.join(d, "surface3d_seed0.png"), dpi=150)
print("wrote", os.path.join(d, "surface3d_seed0.png"))
for m in names:
    g = S[f"{m}_gap"]
    print(m, "shortcut fraction on grid", (g > 0).mean())
