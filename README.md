# Value-update perturbations and stochastic shortcuts in offline goal-conditioned RL

Team 19 project code.

HIQL learns its value function with expectile TD, which is optimistic about stochastic transitions. A random teleporter
that is a bad choice on average can therefore look better than a safe detour. We ask whether a SAM-style perturbation of
the **value update** (gradient taken at `theta + eps`, `||eps|| = rho`) changes this, and how the result depends on the
perturbation **direction**.

| Method | Direction of `eps` |
|---|---|
| HIQL / Adam | none |
| SAM | gradient of the value loss |
| Upward | gradient that raises V at teleport (stochastic) states |
| Projected Upward | Upward, minus the components that change V on normal (deterministic) states to first order |

The experiments are in two parts: a small toy MDP where the true values are known, and OGBench
`pointmaze-teleport-navigate-v0` / `antmaze-teleport-navigate-v0`.

## Repository layout

```
toy/                     Toy MDP experiments (PyTorch, CPU only)
  run_all.sh             reproduces every toy result in order
  results/               tables (summary_tables.md), CSVs, configs and figures of our runs
ogbench_hiql/            OGBench experiments (JAX)
  hiql_perturb.py        the method: HIQL with a perturbed value update
  probes.py              finds teleport / normal states from coordinate jumps in the offline data
  train.py, eval_ogb.py  training and evaluation
  smoke_check.py         checks that rho = 0 equals the original HIQL update, etc.
  report_tables.py, analyze_behaviour.py   tables, figures and behaviour analysis
  scripts/               run_one.sh (one run), run_all.sh (all 42 runs)
  results/               configs, training logs, evaluation CSVs and summary/ of our runs
impls/                   HIQL agent and utilities, from OGBench (MIT, see LICENSE_OGBENCH)
```

Checkpoints are not included (about 4 GB); the scripts below regenerate them.

## Setup

Python 3.10. OGBench training needs an NVIDIA GPU (CUDA 12); the toy experiments need only a CPU.

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

OGBench datasets are downloaded to `~/.ogbench/data` on first use.

## Reproducing the experiments

**Tables from the included evaluation CSVs** (no training):

```bash
cd ogbench_hiql
python report_tables.py 1000000 results/summary       # or 500000
python analyze_behaviour.py 1000000
```

**Toy experiments:**

```bash
cd toy
./run_all.sh 15          # argument = number of worker processes; overwrites toy/results
```

**One OGBench run** (train, then evaluate at 500k and 1M steps with 50 episodes per task):

```bash
cd ogbench_hiql
# scripts/run_one.sh {pointmaze|antmaze} {none|sam|up|pup} RHO SEED [GPU]
scripts/run_one.sh pointmaze pup 0.05 0 0
```

`none` is plain HIQL and ignores RHO. Output goes to `ogbench_hiql/results_repro/`, so the included results are kept.
A quick pipeline test: `STEPS=1000 SAVE_STEPS=1000 EPISODES=1 scripts/run_one.sh pointmaze pup 0.05 0 0`.

**All 42 OGBench runs:** `scripts/run_all.sh`, or start `run_one.sh` on several GPUs. On an RTX 4090, 1M training steps took
about 1.2 h (HIQL), 1.3 h (Upward) and 1.7 h (SAM) with three runs sharing a GPU, and 5.5-6 h for Projected Upward with
a GPU to itself.

**Implementation checks:** `python smoke_check.py OUT_DIR probes/pointmaze/probes.npz`

## Experimental settings

- **HIQL:** expectile 0.7, high/low AWR temperature 3, subgoal steps 25, discount 0.99, batch 1024, Adam 3e-4, target
  rate 0.005, 1M steps. The exact config of each run is in `ogbench_hiql/results/*/configs/`.
- **Perturbation:** applied to the value network and its goal representation only. Actor gradients and TD targets use the
  unperturbed parameters. 64 teleport and 64 normal (state, goal) pairs are drawn per step.
- **Radius:** `rho = 0.05` is the main setting. 0.2 and 1.0 (pointmaze only) were fixed before their runs
  (`ogbench_hiql/results/RHO_SWEEP_PLAN.md`).
- **Seeds:** 3 for OGBench and 5 for the toy MDP. Methods with the same seed share initialisation and minibatch order.

## Results

### Toy MDP

Condition where the detour is better: shortcut succeeds with p = 0.33, true gap V(shortcut) - V(detour) = -1.36.

| Method | rho | Value gap | Correct ranking | Max error on deterministic states |
|---|---|---|---|---|
| Adam | - | +0.28 | 0/5 | 0.008 |
| SAM | 0.05 / 0.2 | +0.31 / +0.51 | 0/5 / 0/5 | 0.23 / 0.10 |
| Upward | 0.05 / 0.2 | -0.51 / -7.26 | 5/5 / 5/5 | 3.58 / 25.4 |
| Projected Upward | 0.05 / 0.2 | +0.13 / -0.34 | 0/5 / 5/5 | 0.012 / 0.075 |

When the shortcut really is better (p = 0.80), every method keeps choosing it. Using mean TD only at the stochastic state
gives a gap of -1.35, so the ranking error comes from the expectile objective itself.

### OGBench

Success rate at 1M steps, the evaluation point fixed in advance, and at 500k; mean (sd) over 3 seeds, 5 tasks x 50 episodes.

| Method (rho = 0.05) | pointmaze 1M | pointmaze 500k | antmaze 1M | antmaze 500k |
|---|---|---|---|---|
| HIQL | 0.177 (0.129) | 0.137 (0.032) | 0.439 (0.066) | 0.397 (0.044) |
| + SAM | 0.176 (0.072) | 0.191 (0.027) | 0.424 (0.063) | 0.427 (0.039) |
| + Upward | 0.252 (0.032) | 0.264 (0.000) | 0.496 (0.067) | 0.493 (0.034) |
| + Projected Upward | 0.321 (0.070) | 0.379 (0.044) | 0.485 (0.019) | 0.463 (0.021) |

- **pointmaze:** the gain mostly does not come from avoiding the teleporter. Upward and Projected Upward stall less in
  front of it and enter it more often. Successes without teleporting occur only with Projected Upward, all in task 2,
  and vary strongly by seed (0.50 / 0.06 / 0.74 at 1M).
- **antmaze:** Upward takes the detour more often in task 2 (teleport rate 0.51 to 0.15 at 1M).
- **Larger radius (pointmaze):** 0.2 and 1.0 did not beat 0.05 for Upward or Projected Upward, and the values diverged
  for Upward at 1.0.
- **Value ranking:** the value gap at the start state does not predict the teleport rate
  (Spearman 0.14 on pointmaze and 0.07 on antmaze at 1M).

**Limitations.** There are only 3 OGBench seeds and the per-seed differences overlap, so these are trends rather than
statistically established improvements. All runs share the same teleport random stream at evaluation, so policies that
behave alike get identical scores (hence the 0.000 sd). In the toy MDP the stochastic and deterministic states are given
by hand. `train_log.csv` and `diag_log.csv` of `pointmaze_rho0.2/pup_seed0` are partly corrupted because a duplicate
process wrote to the same files; its checkpoints and evaluation are not affected.

## Acknowledgement

`impls/` is adapted from [OGBench](https://github.com/seohongpark/ogbench) (MIT License).
HIQL: Park et al., "HIQL: Offline Goal-Conditioned RL with Latent States as Actions", NeurIPS 2023.
