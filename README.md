# DECO-SWARM

> **Decentralized Multi-Agent Reinforcement Learning for 2D Capture the Flag with Learned Inter-Agent Communication (Pure JAX)**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**DECO-SWARM** is an end-to-end Multi-Agent Reinforcement Learning (MARL) research platform built to train autonomous agent teams in continuous 2D Capture the Flag (CTF) arenas on a single consumer GPU.

Agents operate under strict **partial observability**: they perceive the world through ego-centric panoramic semantic raycasts, local proprioception, recurrent memory (`GRU`), and a learned inter-agent communication channel aggregated via permutation-invariant attention/pooling.

![DECO-SWARM v2 2D Capture the Flag Arena](media/arena01.png)

---

## Quickstart (Ubuntu + NVIDIA GPU)

```bash
uv sync                                                    # Python 3.12, jax[cuda12], flax, optax, pygame, tensorboard, matplotlib
uv run pytest                                              # all tests
uv run python scripts/play.py --map ctf_pillars            # play with the keyboard
uv run python scripts/play.py --mode random --laser        # watch random agents with the laser on
uv run python scripts/play.py --exp f2_1v0_mlp --map ctf_open   # play an experiment config (1v0, no opponents)
```

### Training

```bash
uv run python scripts/train.py --exp f2_1v0_mlp --map ctf_open    # new run: 1v0 flag-to-base, MLP policy
uv run python scripts/train.py --exp f2_1v0_curriculum --curriculum nav_1v0   # map curriculum (easy -> hard)
uv run python scripts/train.py --exp f2_1v0_gru --curriculum nav_1v0          # same with 1D-CNN + GRU memory
uv run python scripts/train.py --resume runs/<run>                 # continue from the last checkpoint
uv run tensorboard --logdir runs/                                  # live curves at http://localhost:6006
uv run python scripts/play.py --policy runs/<run> [--greedy]     # watch the trained agent (H: take over)
```

Each run writes `runs/<date>-<time>_<exp>/` with the resolved `config.yaml`, `metrics.csv`, `curves.png`
(matplotlib), `tb/` (TensorBoard) and `ckpt/` (full training state, resumable). PPO settings live in
`configs/train.yaml`, experiment overrides in `configs/experiments/`. More in [commands](documents/commands.md#6-training) and [§7](documents/commands.md#7-testing-a-trained-agent).

Layout: `src/configs` (strict YAML loader, map compiler), `src/sim` (kinematics, collision, raycast, rules, laser),
`src/envs` (`CTFEnv`: reset/step/obs/reward/auto-reset, `LogWrapper`, toy env), `src/rendering` (camera + 5-layer viewer),
`src/models` (actor-critic, multi-discrete distribution), `src/training` (GAE, PPO, logging, checkpoints).
Configs live in `configs/` (meters), maps in `configs/maps/`.

---

## Documentation

- **[SIM_CONTRACT](documents/SIM_CONTRACT.md)** — The simulator interface: units, actions, observation (909), step output. Current version: v2.
- **[Roadmap](documents/new/roadmap.md)** and phase plans ([Phase 0](documents/new/phase0.md), [Phase 1](documents/new/phase1.md), [Phase 2](documents/new/phase2.md)).
- **[Integration decisions](documents/new/integration_decisions.md)** — How `main` and `mozkaya_new` were merged.
- **[Original architecture docs](documents/previous/)** — Chapters 01–06 and the [system overview](documents/README.md), kept for background.

---

## Repository Status

- **`main`** *(active branch)*: Pure-JAX CTF simulator and environment; work happens in feature branches merged by reviewed PRs.
- **`archive/v1-pytorch-cpp`** *(tag `v1.0-nav-archive`)*: Archived v1 single-agent PyTorch + C++ navigation prototype.

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
