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

## Run 4: GRU on the 3-stage curriculum

- **Run:** `runs/20261212-145420_f2_1v0_gru`
- **Command:** `train.py --exp f2_1v0_gru --curriculum nav_1v0`
- **Curriculum:** `nav_1v0` with 3 stages (open → single_obstacle → pillars)
- **Model:** `kind: gru`
  - Encoder: 1D-CNN over the 90 rays (Conv1D 32 k5 ×2, VALID) + Dense 64 on the self state → Dense 256
  - GRU with 256 units; actor and critic heads on top of it
  - 1.22M parameters, against 0.60M for the MLP
- **Recurrent PPO:**
  - the GRU memory is carried through the rollout and wiped at episode starts
  - minibatches are whole 128-step sequences, re-run from the memory at the rollout start
  - `num_minibatches: 8`, because 4 runs out of memory on the 8 GB GPU

| Steps | Stage 0 → 1 | Stage 1 → 2 | Final success | Final ep_len | Final entropy | SPS | Time |
|---|---|---|---|---|---|---|---|
| 65.5M | 13.1M | 19.7M | 1.00 (all maps) | 107.5 | 0.67 | ~43k | ~26 min |

- **Phase 2 gate passed:** GRU 1v0 on `ctf_pillars` reached 1.00, against the ≥ 0.9 target.
- The GRU memorized the open map before it generalized:
  - At 13.1M steps it had 1.00 on `ctf_open` but only 0.02 on the held-out `s1_eval_diamond`. The MLP was at 0.94 there at 6.5M.
  - It generalized only once the obstacle maps arrived, reaching 1.00 on diamond.
  - The larger model fits a single map more easily, so map diversity matters even more for it.
- About 6× slower than the MLP per env step. XLA logs rematerialization and allocator warnings: a static memory estimate of 171–260 GiB that falls back without failing. These may cost speed but are not errors.
- This run did 500 updates instead of 457 (whole chunks), and lr was already 0 for the last 43 of them. That bug is now fixed: `num_updates` is rounded up to whole chunks.

## Dead-end test map

`configs/maps/stage4_deadends/s4_eval_center_trap.yaml` is hand-made and never trained on.
- A central divider plus two walls form a 9 m deep, 7 m wide pocket exactly on the straight line from base to enemy flag.
- The way through is a 7 m gap at the top or bottom.
- The rotated twin pocket faces the carrier on the way home.

Models from Runs 1–4 on this map (256 episodes):

| Model | Success | Median / p90 decision steps |
|---|---|---|
| Run 1: `ctf_open` only | 0.00 | – |
| Run 2: `ctf_pillars` only | 0.28 | 275 / 519 |
| Run 3: MLP curriculum (3 stages) | 1.00 | 163 / 235 |
| Run 4: GRU curriculum (3 stages) | 0.73 | 340 / 512 |

The GRU did worse than the MLP. No training map needed memory, so the GRU never learned to use it ("I already checked this pocket"). In the viewer it wanders in and out of the pocket.

## Generated dead-end maps and a 4-stage curriculum

- **Generator:** `src/configs/mapgen.py` + `scripts/generate_maps.py`. Maps are rotate_180 symmetric and built from:
  - U-shaped pockets, 3.5–6 m wide and 5–9 m deep, open in one of 8 directions
  - a **trap** pocket on the base → flag line, opening towards the own base (85% of maps)
  - a centre divider, sometimes with arms that form two centre pockets
  - straight walls
- **Rules:**
  - at least 3 m between structures and to the border, so every passage is wide enough and nothing gets closed off
  - bases and spawns stay clear of walls
  - every map has at least one dead end
  - every map is reproducible from its seed
- **Tests** (`tests/test_maps.py`), for every map in `configs/maps/`:
  - it compiles
  - every spawn can reach the enemy flag (grid BFS at agent radius)
  - generated maps match their seed
- **Maps:** 16 training maps `stage4_deadends/s4_gen_00..15` (seeds 0–15).
- **`nav_1v0` gained a stage 3, `dead_ends`:**
  - training: the 16 generated maps
  - eval: `s4_eval_center_trap`
  - 25% of resets still replay the earlier stages

## Run 5 / Run 6: MLP vs GRU on the 4-stage curriculum

| | Run 5: MLP | Run 6: GRU |
|---|---|---|
| Run | `runs/20261212-203636_f2_1v0_curriculum` | `runs/20261212-204854_f2_1v0_gru` |
| Steps | 150.7M (1150 updates = 23 whole chunks) | 150.7M |
| Stage 3 (dead ends) reached at | 26.2M | 32.8M |
| Both evals (diamond, center_trap) at 1.00 from | 58.9M | 19.7M |
| Final ep_len / entropy | 125.6 / 1.21 | 120.1 / 0.70 |
| SPS / time | ~250k / ~10 min | ~40k / ~60 min |

### Generalization to maps no model has seen

Besides the curriculum maps, both models were tested on **8 freshly generated dead-end maps** (seeds 100–107, never used in any training run). Each cell is success / median decision steps, from 128 episodes per map with sampled actions.

| Model | Old 7 maps | 16 `s4_gen` (train) | `center_trap` (eval) | **8 fresh maps** |
|---|---|---|---|---|
| Run 3: MLP, 3 stages | 1.00 / 110 | 0.91 / 142 (worst map 0.10) | 1.00 / 163 | 0.96 / 128 |
| Run 4: GRU, 3 stages | 1.00 / 108 | 0.52 / 166 (worst map 0.00) | 0.78 / 320 | 0.53 / 143 |
| **Run 5: MLP, 4 stages** | 1.00 / 112 | 1.00 / 133 | 1.00 / 130 | 0.994 / 124 (p90 225) |
| **Run 6: GRU, 4 stages** | 1.00 / 107 | 1.00 / 127 | 1.00 / **121** | **0.999** / 123 (p90 206) |

Conclusions:
1. **Training on dead ends mattered most for the GRU.** On fresh maps it rose from 0.53 to 0.999. Its memory became useful once the training maps required it.
2. **The GRU is now slightly ahead of the MLP.** It has the shortest median and p90 in every group and the highest success on fresh maps.
   - The advantage is not uniform across maps. On `fresh_05`: MLP 0.95 / 181 steps, GRU 1.00 / 125. On `fresh_04`: GRU 168, MLP 138.
3. **The gap is small, because these dead ends can still be solved without memory.** Pockets are 5–9 m deep and the rays see 25 m, so the agent can see that a pocket is closed before entering it. The MLP gets almost the same result at about 6× the speed.

## Open items / next experiments

- **2.6.3, progress shaping** (`progress_weight > 0`): not run, because sparse rewards learn on every map so far.
- **Maps that need memory:** nested pockets, long corridors and labyrinths whose exit can't be seen from outside (stage 5). These are needed to show a clear GRU advantage over the MLP.
- **GRU speed:** in 1v0 half of the B rows are passive Blue agents that still go through the network. Skipping them would give about 2×. The XLA memory warnings may also be costing speed.
- **Phase 3:** opponents, laser, 2v2.
