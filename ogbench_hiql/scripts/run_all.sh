#!/usr/bin/env bash
# All 42 runs of the report (12 pointmaze, 12 antmaze, 18 extra-radius) one after another on one GPU (several days).
# To parallelise, start scripts/run_one.sh directly with different GPU ids.
# usage: scripts/run_all.sh [GPU]
set -euo pipefail
cd "$(dirname "$0")/.."
GPU=${1:-0}
for ENV in pointmaze antmaze; do for SEED in 0 1 2; do for MODE in none sam up pup; do
  scripts/run_one.sh $ENV $MODE 0.05 $SEED "$GPU"
done; done; done
for RHO in 0.2 1.0; do for SEED in 0 1 2; do for MODE in sam up pup; do
  scripts/run_one.sh pointmaze $MODE $RHO $SEED "$GPU"
done; done; done
