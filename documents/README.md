# DECO-SWARM — Documentation Index

> Central index for all project documentation in `documents/`. All documents listed here are aligned with the live **DECO-SWARM v2** codebase (`SIM_CONTRACT v2`).

---

## 1. Core Reference & Guides

| Document | Status | Purpose & Coverage |
| :--- | :--- | :--- |
| **[SIM_CONTRACT.md](SIM_CONTRACT.md)** | `Current` | **Environment & tensor contract (`v2`):** metric units, `(0,0)` frame, `60 Hz` physics / `10 Hz` decisions, `909`-float obs, `(3,3,3,2)` actions, termination/truncation, auto-reset. |
| **[game_rules.md](game_rules.md)** | `Current` | **CTF game rules:** FTW-based scoring, flag states (`HOME`/`CARRIED`/`STRAY`), laser tagging, respawn, and default reward/episode rules. |
| **[commands.md](commands.md)** | `Current` | **CLI cheatsheet:** `uv`, `pytest`, `play.py`, `train.py`, and GPU throughput benchmarks. |
| **[map_curriculum.md](map_curriculum.md)** | `Current` | **Map design & curriculum guide:** symmetry (`rotate_180`, `mirror_x`, `4-way`, `flip_arena_y`), passage widths, dead ends, segment budget, and Stage 0–5 ladder. |

---

## 2. Architecture & Design Chapters (`architecture/`)

| Chapter | Status | Purpose & Coverage |
| :--- | :--- | :--- |
| **[01_configuration_and_arenas.md](architecture/01_configuration_and_arenas.md)** | `Current` | YAML config domains (`agent`, `simulation`, `environment`, `render`, `train`), metric arena compilation, symmetry modes, and map tooling. |
| **[02_simulation_and_perception.md](architecture/02_simulation_and_perception.md)** | `Current` | 60 Hz/10 Hz headless execution, kinematics, sliding collisions, `909`-float `SIM_CONTRACT v2` observations, and `MultiDiscrete([3,3,3,2])` actions. |
| **[03_environment_rewards_and_curriculum.md](architecture/03_environment_rewards_and_curriculum.md)** | `Current` | `CTFEnv` macro-step loop, `terminated` vs. `truncated`, CTF rules/rewards, `nav_1v0` 5-stage curriculum, and `random_flip_y`. |
| **[04_agent_architecture_and_training.md](architecture/04_agent_architecture_and_training.md)** | `Current` | `RecurrentActorCritic` (`1D-CNN + GRU(256)`), full-rollout PPO/GAE, `--resume` / `--init-from` checkpoints, and planned Phase 3 comms/CTDE/5-rule recovery. |
| **[05_visualization_and_interaction.md](architecture/05_visualization_and_interaction.md)** | `Current` | Read-only 2D viewer, metric-to-pixel camera, 5-layer rendering, `scripts/play.py` modes (`--live-agent`, `--greedy`), and keybinds (`H`, `TAB`, `F1`, `F2`). |
| **[06_development_roadmap.md](architecture/06_development_roadmap.md)** | `Current` | Phased v2 engineering roadmap (`Phase 0–2 Done`, `Phase 3 Next`, `Phase 4–5 Planned`). |

---

## 3. Experiments & Technical Notes (`notes/`)

| Document | Status | Purpose & Coverage |
| :--- | :--- | :--- |
| **[phase2_experiments.md](notes/phase2_experiments.md)** | `Current` | **Phase 2 experiment log:** single-map MLP runs (`ctf_open`, `ctf_pillars`) vs. `nav_1v0` curriculum generalization and held-out eval results. |
| **[xla_cudnn_memory_warning.md](notes/xla_cudnn_memory_warning.md)** | `Current` | **XLA / cuDNN memory investigation:** benchmarks proving the `85–260 GiB` warning is a compile-time cuDNN autotune probe (`2.03 GiB` actual VRAM). |
