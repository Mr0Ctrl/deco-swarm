# DECO-SWARM

> **Decentralized Multi-Agent Reinforcement Learning for 2D Capture the Flag with Learned Inter-Agent Communication (Pure JAX)**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**DECO-SWARM** is an end-to-end Multi-Agent Reinforcement Learning (MARL) research platform built to train autonomous agent teams in continuous 2D Capture the Flag (CTF) arenas on a single consumer GPU.

Agents operate under strict **partial observability**: they perceive the world through ego-centric panoramic semantic raycasts, local proprioception, recurrent memory (`GRU`), and a learned inter-agent communication channel aggregated via permutation-invariant attention/pooling.

![DECO-SWARM v2 2D Capture the Flag Arena](media/arena01.png)

---

## Quickstart (Ubuntu + NVIDIA GPU)

```bash
uv sync                                                    # Python 3.12, jax[cuda12], flax, optax, pygame, pytest
uv run pytest                                              # all tests
uv run python scripts/play.py --map ctf_pillars            # play with the keyboard
uv run python scripts/play.py --mode random --laser        # watch random agents with the laser on
```

Layout: `src/configs` (strict YAML loader, map compiler), `src/sim` (kinematics, collision, raycast, rules, laser),
`src/envs` (`CTFEnv`: reset/step/obs/reward/auto-reset), `src/rendering` (camera + 5-layer viewer), `src/training` (GAE).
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
