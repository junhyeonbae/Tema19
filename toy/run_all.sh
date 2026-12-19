#!/usr/bin/env bash
# Reproduce every toy result (CPU only). Order matters: later stages load checkpoints of earlier ones.
# Existing files under results/ are overwritten.  usage: ./run_all.sh [WORKERS]
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}; W=${1:-15}
# 1. SAM on expectile TD
$PY mdp.py
$PY experiment.py --ps 0.20 0.45 0.80 --seeds 0 1 2 3 4 --workers "$W" --out results/main
for r in 0.01 0.2 0.5 1.0; do
  $PY experiment.py --ps 0.45 --seeds 0 1 2 3 4 --methods expectileTD_sam --rho $r --workers 5 --out results/rho_sweep/rho$r
done
$PY summarize.py; $PY plot.py; $PY plot_env.py
# 2-3. Perturbation direction and flatness
$PY directional.py --workers "$W" --out results/directional/main
$PY summarize_directional.py results/directional/main; $PY plot_directional.py results/directional/main
$PY flatness.py --surf_range 40 --surf_n 41 --out results/directional/flatness; $PY report_flatness.py results/directional/flatness
# 4. Gap direction + high-level actor
$PY gapdir.py main --workers "$W" --out results/gap_direction/main
$PY gapdir.py flat --out results/gap_direction/main; $PY report_gapdir.py results/gap_direction/main
# 5. Two-sided perturbation
$PY bidir.py main --out results/bidirectional_sam/main; $PY report_bidir.py results/bidirectional_sam/main
# 6. Mean TD at the stochastic state only
$PY local_mean_td.py main --out results/local_mean_td/main; $PY report_local_mean_td.py results/local_mean_td/main
# 7. Projected Upward, and all methods at rho = 0.05 / 0.2
$PY projected_upward.py main --out results/projected_upward/main
$PY projected_upward.py matched --out results/projected_upward/main; $PY report_projected_upward.py results/projected_upward/main
$PY projected_upward.py pup_only --rho 0.2 --out results/rho_compare; $PY compare_rho.py --out results/rho_compare
