# Larger-rho sweep (pointmaze-teleport-navigate-v0) — fixed before any run started (2026-11-30 16:15)

* rho in {0.2, 1.0}, applied identically to sam / up / pup; seeds 0 1 2; 1M steps; everything else identical to
  results/ogbench_perturb (same code, probes, data, init, minibatch order, target update, eval at step 1M, 50 ep/task).
* Why these values: at rho=0.05 the immediate teleport-probe change was ~+0.6 (pup) / +1.3 (up), while the start-state
  candidate gap V(w_R)-V(w_D) was ~+10..+50. 0.2 = the extra toy radius; 1.0 = linear extrapolation where the
  immediate change reaches the gap scale. No other value will be added after seeing results.
* Baseline HIQL (rho=0): reused from results/ogbench_perturb (identical seeds; rho=0 == original HIQL).
* Primary question: does detour (no-teleport progress / success_no_teleport) increase, and does teleport decrease?
