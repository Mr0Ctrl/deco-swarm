# 06. v2 Development Roadmap (Pure-JAX CTF & Communication)

**Navigation:** [Index](../README.md) | **Previous:** [05. Visualization & Interaction](05_visualization_and_interaction.md)

---

## Overview

This roadmap tracks the phased engineering plan for **DECO-SWARM v2**—a pure-JAX 2D Capture the Flag (CTF) simulator and Multi-Agent Reinforcement Learning (MARL) framework with learned inter-agent communication—built on the architecture principles in chapters `01`–`05`.

```mermaid
flowchart LR
    P0["Phase 0: Env & Configs (Done)"] --> P1["Phase 1: JAX Physics & Rays (Done)"]
    P1 --> P2["Phase 2: Viewer, Maps & 1v0 RL (Done)"]
    P2 --> P3["Phase 3: 2v2 Bots, Comms & MAPPO (Next)"]
    P3 --> P4["Phase 4: League Self-Play"]
    P4 --> P5["Phase 5: Ablations & Analysis"]
```

---

## Phase 0: Environment & Project Skeleton — `[Done]`

1. **`uv` + JAX CUDA Environment:**
   - Configured `uv` workspace with CUDA-enabled `jax`, `flax`, `optax`, `pyyaml`, `numpy`, `pygame`, and `pytest` on the target RTX 3070 Laptop GPU (`8192 MiB`).
2. **Repository Layout & Config Schemas:**
   - Modular packages: `src/configs/`, `src/sim/`, `src/envs/`, `src/models/`, `src/training/`, `src/rendering/`, `scripts/`, and `tests/`.
   - Frozen, JAX-PyTree-compatible config dataclasses (`src/configs/schema.py`), YAML loaders (`src/configs/loader.py`), and `SIM_CONTRACT v2` (`documents/SIM_CONTRACT.md`).
- **Verification Gate:** Unit tests passing for YAML parsing, `rotate_180`/`mirror_x`/`4-way` arena symmetry validation, `MAX_SEGMENTS = 64` padding + `segment_mask`, and pure-JAX `flip_arena_y`.

---

## Phase 1: Pure-JAX Headless 2D CTF Physics & Perception (`src/sim/`, `src/envs/`) — `[Done]`

1. **Immutable `EnvState` PyTree:**
   - Fixed-shape arrays for `2 × max_team_size` agents, `2` flags (home/carried/stray + auto-return timers), `2` bases, `score`, `map_id`, `flipped`, and padded wall segments.
2. **60 Hz Kinematics & Sliding Collisions:**
   - Pure-JAX kinematics (`rotate` + Quake-normalized `move + strafe`), 2-pass circle-segment sliding collision resolution (with degenerate-segment and zero-distance guards), and symmetric circle-circle agent push-out.
3. **CTF Game Mechanics:**
   - Enemy flag pickup, drop-on-tag, teammate flag return, `15 s` stray auto-return, `requires_own_flag_at_home` capture scoring, and `0.8 s` cooldown 1-hit laser tagging with `2.5 s` respawn.
4. **10 Hz Semantic Raycast & Ego Observation:**
   - Vectorized (`jax.vmap`) `90`-ray `120°` FOV ray-segment + ray-circle intersections returning `909` floats (`90 × 10` Solid/Flag/Base groups + `9` self/HUD scalars).
- **Throughput Gate:** `jax.lax.scan` + `jax.vmap` across `512` parallel arenas achieves **`~30k–43k` RL steps/sec** headless on GPU, with deterministic seed/checkpoint tests passing.

---

## Phase 2: 2D Viewer, Map Curriculum & `1v0` Navigation RL — `[Done]`

1. **Decoupled 2D Viewer (`src/rendering/`, `scripts/play.py`):**
   - Virtual 2D camera, 5-layer CTF drawing, `--mode human | random | policy`, `--live-agent`, `--greedy`, `H` human takeover, `TAB` agent switching, `F1` ray overlay, and `F2` reset with GRU memory clearing.
2. **Map Suite & Symmetric Tooling (`configs/maps/`, `scripts/`):**
   - 5-stage map suite (`ctf_open`, `stage1_single`, `stage2_multi`, `stage3_corridors`, `stage4_deadends`) with held-out `_eval_` maps, interactive `map_editor.py`, procedural `generate_maps.py`, and PNG `render_maps.py`.
3. **Baseline & Recurrent `1v0` PPO (`src/models/`, `src/training/`):**
   - Feed-forward `ActorCritic` (`mlp`) and `RecurrentActorCritic` (`1D-CNN + ScannedRNN GRU(256)`).
   - Curriculum trainer (`nav_1v0.yaml`) with `25%` replay mixing, `random_flip_y` 50/50 runtime mirroring, atomic `--resume`, and weight-only `--init-from` fine-tuning.
- **Upcoming Arena Expansion:** **Stage 5 (Dynamic Moving Walls / Gates)** to test temporal obstacle timing before multi-agent combat.

---

## Phase 3: `2v2` Combat, Heuristic Bots, Communication & CTDE MAPPO — `[Next]`

1. **Scripted Heuristic Bots & `2v2` Laser Combat:**
   - Enable `tagger.enabled: true` and train `2v2` teams against rule-based attacker/defender bots.
2. **Teammate Communication & CTDE Critic:**
   - Add permutation-invariant **Attention / Mean-Max Pooling** over incoming teammate messages (enabling zero-shot `2v2` $\rightarrow$ `3v3` $\rightarrow$ `5v5` scaling), a continuous communication head $m_t \in [-1, 1]^d$, and a centralized CTDE critic conditioned on global arena state during training.
3. **Checkpoint Hardening:**
   - Add stage-scoped milestones and intra-stage collapse rollback + LR annealing (`5-rule` checkpoint system).
- **Verification Gate:** Consistent wins against heuristic bots, gradient/shape invariance across `2v2`/`3v3`/`5v5`, and zero memory leakage across episode boundaries.

---

## Phase 4: League Self-Play — `[Planned]`

1. **Opponent Pool Self-Play:**
   - Train communication-enabled policies against a mixed **Opponent Pool** (`70%` latest self-play + `30%` historical snapshots) to prevent cyclic forgetting and rock-paper-scissors collapse.
- **Verification Gate:** Stable win-rate and ELO progression against historical checkpoints without strategy collapse.

---

## Phase 5: Scientific Evaluation & Ablations — `[Planned]`

1. **Statistical Validation:** Run **5 random seeds** per configuration and compare win rates / capture times with **Mann-Whitney U tests**.
2. **Communication Causal Ablations:** Evaluate **channel-zeroing** (muting comms) and **message-shuffling** (randomizing teammate messages) to verify causal reliance on communication.
3. **Emergent Protocol Analysis & Scaling:** Measure zero-shot scaling (`2v2` $\rightarrow$ `3v3` $\rightarrow$ `5v5`) and analyze emitted messages $m_t$ via **PCA / t-SNE** + **K-Means & Silhouette** clustering.

---

**Navigation:** [Index](../README.md) | **Previous:** [05. Visualization & Interaction](05_visualization_and_interaction.md)
