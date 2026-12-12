# Phase 2 Experiment Log

The 1v0 task: one Red agent has to fetch the Blue flag and bring it to its own base. Blue is passive (`opponents: none`) and the laser is off. An episode is a **success** if it ends with a capture (`score_limit: 1`) before the 60 s time limit (`max_steps: 600` at 10 Hz).

## Common setup

| | |
|---|---|
| Hardware | RTX 4060 Laptop GPU |
| Algorithm | IPPO with parameter sharing (`src/training/ppo.py`) |
| Model | MLP actor-critic, 2 × 256 tanh, separate trunks (`train.model.kind: mlp`) |
| PPO | 1024 envs × 128 steps (131,072 env steps per update), 4 epochs, 4 minibatches, lr 3e-4 annealed to 0, γ 0.99, λ 0.95, clip 0.2, entropy 0.01, vf 0.5, grad norm 0.5 |
| Observation | `SIM_CONTRACT` v2: 909 values (90 rays × 10 + 9 self) |
| Rewards | sparse: pickup +1, capture +10, win +20, wall contact −0.02 per step; `progress_weight: 0` (no shaping) |
| Best return | about 31 (pickup + capture + win) |

Metrics:
- **First capture** = first update where any episode ended in a capture.
- **Stable ≥90%** = the env step after which training success never drops below 0.9 again.
- **Cross-map success** = 256 episodes per map with sampled actions, one episode per env (`make_evaluator` in `src/training/curriculum.py`).

---

## Run 1: single map `ctf_open`

- **Run:** `runs/20261211-160542_f2_1v0_mlp`
- **Command:** `train.py --exp f2_1v0_mlp --map ctf_open` (trained in 3 parts with `--resume`)
- **Commit:** `57d2c9e`

| Steps | First capture | Stable ≥90% | Final success | Final ep_len | Final entropy | SPS | Time |
|---|---|---|---|---|---|---|---|
| 52.4M | 2.4M | 5.0M | 1.00 | 102.5 | 0.92 | ~243k | ~4 min |

Observations:
- Sparse rewards alone are enough on the open map: no shaping was needed, and the wall penalty did not stop it from learning.
- ep_len drops to about 103 decision steps (about 10 s), close to the shortest possible round trip.
- Early curves have gaps (no finished episodes in some updates). This is an artifact, not a bug: all 1024 envs start together, so they all time out in the same update.
- In the viewer it heads straight for the flag and back, with no hesitation.

## Run 2: single map `ctf_pillars`

- **Run:** `runs/20261211-173114_f2_1v0_mlp`
- **Command:** `train.py --exp f2_1v0_mlp --map ctf_pillars`

| Steps | First capture | Stable ≥90% | Final success | Final ep_len | Final entropy | SPS | Time |
|---|---|---|---|---|---|---|---|
| 52.4M | 4.7M | 16.8M | 1.00 | 105.8 | 0.77 | ~251k | ~4 min |

Observations:
- The memoryless MLP solves `ctf_pillars` without a curriculum, but it needs about 3× more steps than the open map to become stable.
- Around 13M steps there is a temporary drop to 0 success before it recovers to 1.0.

## Run 3: curriculum `nav_1v0`

- **Run:** `runs/20261211-175911_f2_1v0_curriculum`
- **Command:** `train.py --exp f2_1v0_curriculum --curriculum nav_1v0`
- **Commit:** `4112052`
- **Curriculum:** the next stage starts once training success on the current stage **and** on its held-out eval map reach 0.9. While on a later stage, 25% of resets replay maps from earlier stages.
  - Stage 0, `open`: train `ctf_open`
  - Stage 1, `single_obstacle`: train `s1_center_box`, `s1_center_wall`, `s1_diag_monolith`, `s1_wide_barrier`; eval `s1_eval_diamond` (never trained on)
  - Stage 2, `pillars`: train `ctf_pillars`

| Steps | First capture | Stable ≥90% | Stage 0 → 1 | Stage 1 → 2 | Final success | Final ep_len | Final entropy | SPS | Time |
|---|---|---|---|---|---|---|---|---|---|
| 150.7M | 2.4M | 8.9M | 6.6M | 13.1M | 1.00 (all maps) | 107.5 | 0.74 | ~236k | ~11 min |

Observations:
- All stages were done after 13M steps. The remaining ~137M steps were spent on the last stage, which was easy by then. 150M is far more than needed for these maps.
- After moving to stage 1 it reached 1.0 within one chunk (6.5M steps). The open-field skill carried over to single obstacles almost directly.
- Multi-map training costs little: about 236k SPS against about 243–251k for single-map runs.

---

## Cross-map generalization

Each final model was played on every map. **Bold** marks the maps a model was trained on; `s1_eval_diamond` is held out for all three models.

| Model | ctf_open | s1_center_box | s1_center_wall | s1_diag_monolith | s1_wide_barrier | s1_eval_diamond | ctf_pillars |
|---|---|---|---|---|---|---|---|
| Run 1: `ctf_open` only | **1.00** | 0.74 | 1.00 | 1.00 | 0.02 | 0.92 | 0.00 |
| Run 2: `ctf_pillars` only | 0.34 | 1.00 | 1.00 | 0.39 | 0.77 | 1.00 | **1.00** |
| Run 3: curriculum | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | 1.00 | **1.00** |

**Single-map models memorize their map.**
- The `ctf_open` model fails almost completely where the direct line is blocked (`s1_wide_barrier` 0.02, `ctf_pillars` 0.00). It never had to learn to go around an obstacle.
- The `ctf_pillars` model is better on obstacle maps but loses the open map (0.34). Its learned detours are tied to its own layout.

**Diversity generalizes.** The curriculum model succeeds on every map, including the held-out `s1_eval_diamond`, with the same network, reward and number of samples per map.

An early checkpoint makes the same point. In a short curriculum test, the model after 6.5M steps on `ctf_open` alone already reached 0.94 on `s1_eval_diamond`. The final 52M-step `ctf_open` model fails on other maps. So the longer a model trains on a single map, the more it over-fits: entropy drops and the policy turns into a fixed route.

## Open items / next experiments

- **2.6.3, progress shaping** (`progress_weight > 0`): not run, because sparse rewards already learn. It is worth trying on harder maps if they stall.
- **Harder maps** (stage 2–4: multiple obstacles, labyrinths, dead ends) are needed before the curriculum becomes a real challenge. With them we can test where the memoryless MLP breaks down.
- **2.7, CNN + GRU:** compare against the MLP on the same curriculum. Phase 2 gate: GRU ≥90% on 1v0 `ctf_pillars`.
- **Shorter curriculum runs:** for these maps 30–40M steps is enough (the lr annealing runs over `total_timesteps`).
