#!/usr/bin/env bash
# Train one run, then evaluate its 500k and 1M checkpoints.
# usage: scripts/run_one.sh {pointmaze|antmaze} {none|sam|up|pup} RHO SEED [GPU]
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=$1; MODE=$2; RHO=$3; SEED=$4; GPU=${5:-0}
ENV=$NAME-teleport-navigate-v0
PY=${PYTHON:-python}
STEPS=${STEPS:-1000000}; SAVE=${SAVE_STEPS:-500000,1000000}; EPISODES=${EPISODES:-50}
RES=${RESULTS:-results_repro}/${NAME}_rho$RHO
PROBES=probes/$NAME/probes.npz
[ -f "$PROBES" ] || $PY probes.py --env "$ENV" --out "probes/$NAME" > /dev/null
RUN=$RES/runs/${MODE}_seed$SEED
mkdir -p "$RUN"
CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false $PY train.py --env "$ENV" --probes "$PROBES" --mode "$MODE" \
  --rho "$RHO" --seed "$SEED" --steps "$STEPS" --save_steps "$SAVE" --out "$RUN" > "$RUN/stdout.log" 2>&1
for S in ${SAVE//,/ }; do
  JAX_PLATFORMS=cpu $PY eval_ogb.py --env "$ENV" --probes "$PROBES" --run_dir "$RUN" --step "$S" --episodes "$EPISODES" \
    --out "$RES/eval_step$S" > "$RUN/eval_step$S.log" 2>&1
done
echo "done: $RUN"
