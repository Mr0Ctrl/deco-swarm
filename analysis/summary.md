# LSTM Hyperparameter Sweep — Analysis Summary

- **Runs analyzed:** 13 (`12` overnight `seed=0` runs + `base_s1` clean `seed=1` reference; `nav_1v0_proc`, `max_chunks_per_stage: 2`, `max_range_m: 50 m`)
- **Eval protocol:** `scripts/eval_memory.py --map eval --episodes 64` (paired `keep` vs `wipe_on_cap`, median steps)
- **Two important caveats:**
  1. **`base_s0` (`20261231-063144`)** flatlined at `0.00` from chunk 1 (sparse-reward cold-start failure). **`base_s1` (`20261231-205952`, `seed=1`)** provides the clean `0.57` baseline reference.
  2. **`num_steps` chunk-size confound:** Because `updates_per_chunk` was fixed at `50` and `max_chunks_per_stage: 2` counts *chunks* (not env steps), `steps_128` had `25` chunks (`15` chunks = `49M` steps on Stage 5 `procedural`), whereas `steps_512` had `7` chunks (stopped in Stage 3, `0` steps on Stages 4–5). All `T=256` sweeps (`gamma`, `hidden`, `gae_lambda`, `ent_coef`, `vf_coef`) are **100% fair** (`13 × 6.55M`).

## Leaderboard & Paired Wilcoxon Significance (`wipe_T2+ - keep_T2+`)

| Rank | Policy | Time | Avg `comp` | `w_comp` | `dComp` | Median `T1..T4` | Speedup | Paired Gain (s) | Paired `n` | Wilcoxon `p` | `proc` | `s405` | `s502` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `steps_128` | 59m | **0.81** | 0.78 | +0.03 | `255/217/179/179` | 1.11× | +0.80s | 1103 | `1.91e-25` | 0.97 | 0.92 | 0.78 |
| 2 | `ent_0005` | 62m | **0.77** | 0.76 | +0.01 | `237/207/166/168` | 1.09× | +0.00s | 1070 | `0.0023` | 0.94 | 0.91 | 0.53 |
| 3 | `gae_098` | 62m | **0.76** | 0.67 | +0.09 | `288/240/171/159` | 1.22× | +0.60s | 1011 | `3.13e-19` | 0.94 | 0.77 | 0.61 |
| 4 | `gamma_099` | 62m | **0.75** | 0.74 | +0.01 | `294/179/175/168` | 1.10× | +0.30s | 1052 | `1.93e-06` | 0.92 | 0.86 | 0.44 |
| 5 | `ent_002` | 62m | **0.70** | 0.68 | +0.02 | `286/230/172/172` | 1.23× | +0.90s | 991 | `2.40e-39` | 0.94 | 0.77 | 0.19 |
| 6 | `hidden_128` | 51m | **0.66** | 0.65 | +0.00 | `252/208/209/198` | 1.18× | +0.00s | 973 | `0.1313` | 0.92 | 0.33 | 0.34 |
| 7 | `gamma_0997` | 62m | **0.60** | 0.55 | +0.06 | `316/225/194/156` | 1.41× | +0.50s | 847 | `1.08e-05` | 0.86 | 0.50 | 0.02 |
| 8 | `base_s1` | 0m | **0.57** | 0.57 | +0.00 | `294/246/213/192` | 1.14× | +0.40s | 845 | `1.40e-11` | 0.89 | 0.03 | 0.16 |
| 9 | `gae_090` | 63m | **0.45** | 0.42 | +0.03 | `434/272/183/179` | 1.24× | +0.30s | 636 | `0.0141` | 0.67 | 0.00 | 0.00 |
| 10 | `hidden_512` | 98m | **0.36** | 0.35 | +0.01 | `484/257/224/200` | 1.29× | +1.00s | 554 | `0.0028` | 0.50 | 0.00 | 0.00 |
| 11 | `steps_512` | 82m | **0.29** | 0.24 | +0.04 | `552/331/214/184` | 1.40× | +0.20s | 405 | `0.1120` | 0.39 | 0.00 | 0.00 |
| 12 | `vf_10` | 62m | **0.20** | 0.17 | +0.02 | `442/250/221/239` | 1.81× | +2.20s | 275 | `5.75e-09` | 0.30 | 0.03 | 0.00 |
| 13 | `base_s0` | 61m | **0.00** | 0.00 | +0.00 | `-/-/-/-` | - | - | 0 | `n/a` | 0.00 | 0.00 | 0.00 |

## Generated Figures

- `figures/01_leaderboard_completion.png` — Keep vs wipe-on-capture completion across all 12 runs
- `figures/02_training_curves.png` — Smoothed PPO success, return, episode length, and entropy curves
- `figures/03_map_heatmap.png` — Per-map completion heatmap (`12 policies × 7 eval maps`)
- `figures/04_lap_times_and_memory.png` — In-episode `T1..T4` curves on `procedural` & paired causal memory gains
- `figures/05_parameter_sweeps.png` — Single-variable ablation bar plots for every cognitive hyperparameter

## Note on `10 m` vs `50 m` Ray Range

Earlier baseline runs (`20261230-161418`, `20261230-214429`) trained at `65.5M` steps with `max_range_m: 10 m`. This overnight 12-run batch ran after commit `9d1f518` changed `configs/agent.yaml` to `max_range_m: 50 m`. Do **not** mix `10 m` and `50 m` numbers in the same ablation chart without labeling the ray range clearly.
