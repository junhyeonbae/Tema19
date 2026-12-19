# SAM-style value-update perturbations for offline goal-conditioned RL

Team 19 project code.

Code for training HIQL with a SAM-style perturbation of the value update, on a toy MDP and on OGBench
`pointmaze-teleport-navigate-v0` / `antmaze-teleport-navigate-v0`. The perturbation direction is set by `--mode`:

| `--mode` | Method | Perturbation direction |
|---|---|---|
| `none` | HIQL | none |
| `sam` | SAM | gradient of the value loss |
| `up` | Upward | gradient that raises V at teleport states |
| `pup` | Projected Upward | Upward, minus the components that change V on normal states |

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

## Acknowledgement

`impls/` is adapted from [OGBench](https://github.com/seohongpark/ogbench) (MIT License).
HIQL: Park et al., "HIQL: Offline Goal-Conditioned RL with Latent States as Actions", NeurIPS 2023.
