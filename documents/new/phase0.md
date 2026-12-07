# Phase 0: Foundation and Learning (Detailed Plan)

> Parent plan: [`roadmap.md`](roadmap.md) → Phase 0.
> **Goal:** Learn the tools, set up the repo skeleton, write configs and the arena compiler, understand JaxMARL's MAPPO code, and run it on our GPU.
> **Duration:** ≈1–2 weeks. Sub-phases proceed sequentially. 0.3 (JAX exercises) and 0.7 (JaxMARL) can run in parallel with the others.
> **Workflow:** Each sub-phase has an **output** and a **definition of done**. Once the criterion is met, commit that sub-phase separately.

---

## Overview

| # | Sub-phase | Output | Est. duration |
| :--- | :--- | :--- | :--- |
| 0.1 | Python + JAX environment | `.venv`, JAX seeing GPU | 0.5 day |
| 0.2 | Repo skeleton | `pyproject.toml`, package layout, empty tests passing | 0.5 day |
| 0.3 | JAX fundamentals (exercises) | Small scripts under `scratch/` | 2–3 days |
| 0.4 | Config files (JSON) | `configs/*.json`, `configs/arenas/*.json` | 1 day |
| 0.5 | Config loader | `config/` module + tests | 1–2 days |
| 0.6 | Arena compiler | Segment array + mask + symmetry check + tests | 1–2 days |
| 0.7 | JaxMARL `mappo_rnn` study | Training on GPU + reading notes | 2–3 days |
| 0.8 | PPO/GAE and first training piece | `training/gae.py` + test against NumPy reference | 1 day |
| 0.9 | `SIM_CONTRACT.md` v0 draft | Units, action, and observation contract | 0.5 day |

---

## 0.1 — Python + JAX environment

**Current state:** RTX 4060 Laptop (8 GB), driver 535 (CUDA 12.2), system Python 3.10, `uv` installed.

**Tasks**
1. Use Python 3.12: `uv python install 3.12`. Recent JAX releases dropped Python 3.10 support, and this avoids touching system Python.
2. Create a virtual environment at the project root (`uv venv --python 3.12`).
3. Core packages (proposal—let's decide together before adding):
   - `jax[cuda12]`: simulation and training
   - `flax`: networks (JaxMARL uses this too)
   - `optax`: optimizer
   - `numpy`, `pytest`
   - Deferred for later: `pygame` (Phase 1 viewer), `orbax-checkpoint` and `tensorboardX` (Phase 2)
4. GPU check:
   ```bash
   python -c "import jax; print(jax.devices()); print(jax.numpy.ones(3).device)"
   ```
   You should see `CudaDevice`. If you see `CpuDevice` or a `ptxas`/driver warning, update the NVIDIA driver to 550+.
5. Learn memory settings: JAX preallocates 75% of GPU memory by default, which causes issues if the viewer and training run simultaneously. Use `XLA_PYTHON_CLIENT_PREALLOCATE=false` or `XLA_PYTHON_CLIENT_MEM_FRACTION=0.5` when needed.

**Definition of done:** `jax.devices()` shows the GPU. 4096×4096 matrix multiplication is markedly faster than on CPU (measure as an exercise, remember to call `block_until_ready()`).

> Note: Set up the same environment on the second laptop (RTX 3070) as well. Pinning package versions in `uv.lock` ensures both machines use the exact same environment.

---

## 0.2 — Repo skeleton

**Recommended layout** (chosen as default: `src/deco_swarm/sim` instead of `src/sim`, because generic names like `sim` and `envs` can collide with other packages):

```
deco-swarm/
├── pyproject.toml
├── uv.lock
├── .gitignore            # .venv/, __pycache__/, runs/, checkpoints/, scratch/
├── configs/
│   ├── agent.json
│   ├── physics.json
│   ├── observation.json
│   ├── game_rules.json
│   ├── rewards.json
│   ├── render.json
│   └── arenas/
│       └── ctf_open_v0.json
├── src/deco_swarm/
│   ├── __init__.py
│   ├── config/           # loader + dataclasses (0.5) + arena compiler (0.6)
│   ├── sim/              # Phase 1
│   ├── envs/             # Phase 1
│   ├── models/           # Phase 2
│   ├── training/         # starts with gae.py in 0.8
│   ├── rendering/        # Phase 1
│   └── eval/             # Phase 3+
├── tests/
│   └── test_smoke.py
├── scratch/              # exercises, not committed to git
└── documents/
```

**Tasks**
1. `pyproject.toml`: project name, Python version (`>=3.12`), dependencies, `testpaths = ["tests"]` under `[tool.pytest.ini_options]`.
2. Install the package in editable mode (`uv pip install -e .` or `uv sync`) so `from deco_swarm.config import ...` works in tests.
3. `tests/test_smoke.py`: a single test verifying the package imports and `jax.devices()` runs without error.
4. Determinism note: Phase 1 will add a "same seed, same result" test. Some GPU ops are non-deterministic, so setting `XLA_FLAGS=--xla_gpu_deterministic_ops=true` in `tests/conftest.py` (via `os.environ` before importing JAX) is a good habit to start now.

**Definition of done:** `pytest` runs and the smoke test passes.

---

## 0.3 — JAX fundamentals (exercises)

The goal here is not to produce production code, but to **build intuition**. Write each exercise as a small script under `scratch/`. Predict the output, run it, and compare with your prediction.

### A. `jit` and tracing
- Put `print(x)` inside a `jit`-compiled function and call it twice. How many times does it print, and what does it print? (Answer: only on the first call, printing a tracer object.) Compare with `jax.debug.print`.
- Write `if x > 0:` inside a function and run it with `jit`. Read the error. Then rewrite the same logic with `jnp.where` and `jax.lax.cond`.
- Call the same function with different shapes and observe recompilation. **Lesson:** Fixed shapes are the reason for the "padding + mask" decision in Phase 1.
- Use `static_argnums`: what changes when passing an integer as static?

### B. `vmap`
- Write a function that pushes a single 2D point out of a wall segment: `push(pos, seg) -> pos`. Run it on one point, then `vmap` over 4096 points, then nested `vmap` over 4096 points × 64 segments.
- Play with `in_axes`: share segments across all envs while keeping positions per-env (`in_axes=(0, None)`).

### C. `lax.scan`
- Write a simple 1D point-mass environment: `state = (pos, vel)`, action = acceleration. `step(state, action) -> (new_state, reward)`.
- Implement a 100-step rollout first with a Python `for` loop, then with `lax.scan`. Compare their `jit` compile times and runtimes.
- Then `vmap` it to 4096 envs and measure **SPS** (steps per second)—a mini rehearsal for the Phase 1 SPS benchmark.

### D. PyTree
- Try an `EnvState`-like structure three ways: `NamedTuple`, `flax.struct.dataclass`, plain `dict`. Print shapes using `jax.tree_util.tree_map(lambda x: x.shape, state)`.
- Observe how `vmap` prepends a batch axis to every leaf of a state.
- A frozen standard `dataclass` is **not** a PyTree. What happens when you pass it to `jit`? (Important for the config design in 0.5.)

### E. PRNG keys
- `key = jax.random.key(0)`; split keys with `jax.random.split`. Verify that reusing the same key gives the same number. **Rule:** A key is used once.
- Generate keys for 4096 envs with `split(key, 4096)` and pass them to a `vmap`ped reset.
- Carry the key inside `lax.scan` and split it on every step.

**Definition of done:** You can answer these questions without looking at code:
1. Why can't we use Python `if` inside `jit`?
2. What is the difference between `vmap` and `lax.scan`—which is parallel and which is sequential?
3. Should a config object be passed to `jit` as static or as a PyTree? Why?
4. How is a PRNG key threaded through a rollout?

---

## 0.4 — Config files (JSON)

**Principles**
- Units are meters / seconds / degrees. Put the unit in the key name: `radius_m`, `max_speed_mps`, `turn_rate_dps`, `fov_deg`, `tick_hz`. This catches unit mismatches at read time.
- Undecided fields are `null` and marked as "pending decision" in the schema (see 0.5).
- Initial values: pixel values from v1 docs converted via 1000 px → 50 m (×0.05). These will be tuned by playing in the viewer during Phase 1.

**Proposed contents (draft)**

`agent.json`
```json
{
  "body": { "radius_m": 0.5, "max_speed_mps": 9.0, "turn_rate_dps": 200.0 },
  "perception": { "ray_count": 90, "fov_deg": 180.0, "max_range_m": 25.0 }
}
```

`physics.json`
```json
{ "tick_hz": 60.0, "action_repeat": 6, "collision_iterations": 2, "max_segments": 64 }
```

`observation.json`
```json
{
  "ray_classes": ["none", "wall", "ally", "enemy", "own_flag", "enemy_flag", "own_base", "enemy_base"],
  "ray_hit_carrier_bit": true,
  "ego_bearings": ["own_base", "enemy_flag_stand"],
  "self_state": ["carrying_flag", "own_flag_stolen", "in_own_half", "respawn_timer"]
}
```

`game_rules.json` (open points are `null` here)
```json
{
  "episode": { "max_decision_steps": 300 },
  "flag": { "pickup_radius_m": 1.0, "dropped_flag_returns_to_stand": true },
  "capture": { "requires_own_flag_at_home": null },
  "laser": {
    "enabled": false,
    "range_m": null,
    "cooldown_s": null,
    "only_in_own_half": null,
    "carrier_can_fire": null
  },
  "respawn": { "delay_s": null, "protection_s": null }
}
```

`rewards.json`, `render.json`: same idea. Shaping weights stay `null` for now (filled in Phase 2). `render.json` holds window size and `pixels_per_meter`. Pixel conversion happens **only** in the viewer.

`arenas/ctf_open_v0.json`
```json
{
  "name": "ctf_open_v0",
  "size_m": [50.0, 30.0],
  "symmetry": "mirror_x",
  "walls": {
    "segments": [ [[25.0, 5.0], [25.0, 10.0]] ],
    "boxes":    [ [12.0, 12.0, 4.0, 6.0] ]
  },
  "teams": {
    "red":  { "base": { "center": [4.0, 15.0], "radius_m": 3.0 },
              "flag_stand": [4.0, 15.0],
              "spawns": [[6.0, 12.0, 0.0], [6.0, 18.0, 0.0]] },
    "blue": { "base": { "center": [46.0, 15.0], "radius_m": 3.0 },
              "flag_stand": [46.0, 15.0],
              "spawns": [[44.0, 12.0, 180.0], [44.0, 18.0, 180.0]] }
  }
}
```
Note: `boxes` in this example is intentionally asymmetric to test the symmetry check. On the real map, add the mirrored box for the Blue side.

**Definition of done:** All files are valid JSON (`python -m json.tool file.json`). Every `null` field corresponds to an item in [`roadmap.md`](roadmap.md) → "Open Points".

---

## 0.5 — Config loader

**Design decisions**
1. **Frozen dataclass**, nested structure: `AgentConfig(body=BodyConfig(...), perception=PerceptionConfig(...))`. Use `tuple` instead of `list`, otherwise the object isn't hashable.
2. **Configs pass into `jit` as static.** They determine shapes and constants (`ray_count`, `max_segments`...). Hashable frozen dataclasses fit well. Array data (arena segments) is not config: it is produced as a separate PyTree in 0.6.
3. **Strict validation:**
   - Key in JSON not present in dataclass → error (typo protection: `max_sped_mps`).
   - Key in dataclass missing from JSON → error.
   - Type mismatch → error. Allow `int` → `float` conversion; `"9.0"` (string) → error.
4. **`null` policy:**
   - Field typed `float` receiving `null` → error with full path, e.g., `"game_rules.laser.range_m: null but required"`.
   - Field typed `float | None` means "pending decision", so `null` is allowed.
   - Small `require(value, name)` helper at use sites: raises a clear error if `None`. This lets Phase 1 run without waiting for Phase 3 decisions. Once decided in Phase 3, the type becomes `float` and the loader no longer accepts `null`.
5. **Single entry point:** `load_all(config_dir) -> Configs` loads everything at once. Simulation code never reads files; it only receives this object.
6. (Optional, can wait) CLI override: `--set physics.tick_hz=30`. Priority: CLI > JSON. Keep no in-code defaults so there is a single source of truth.

**Tests to write (`tests/test_config.py`)**
- [ ] Real configs in the repo load without error.
- [ ] Assigning to an attribute raises `FrozenInstanceError`.
- [ ] `hash(configs)` works.
- [ ] Unknown key → error, message contains full key path.
- [ ] Missing key → error.
- [ ] `null` on required field → error. `null` on optional field → `None`.
- [ ] String given for numeric field → error. `int` given for `float` field → `float`.
- [ ] `require(None, "x")` raises; `require(3.0, "x")` returns the value.

Generate temporary JSON files using the `tmp_path` fixture for tests; never mutate real configs.

**Definition of done:** All tests pass.

---

## 0.6 — Arena compiler

**Input:** `ArenaConfig` (loaded from JSON as in 0.5). **Output:** a fixed-shape PyTree:

```
Arena
├── segments       float32 (MAX_SEGMENTS, 4)   # [x1, y1, x2, y2], padding rows 0
├── segment_mask   bool    (MAX_SEGMENTS,)
├── base_center    float32 (2, 2)              # [team, xy]  0 = red, 1 = blue
├── base_radius    float32 (2,)
├── flag_stand     float32 (2, 2)
├── spawns         float32 (2, MAX_PER_TEAM, 3) # [x, y, heading_deg]
└── size           float32 (2,)
```

**Steps**
1. Outer boundary: 4 segments automatically added for `[0, W] × [0, H]`.
2. Each box `[x, y, w, h]` → 4 segments.
3. Free segments added as-is.
4. If total exceeds `MAX_SEGMENTS` → raise error (never silently truncate).
5. Pad remaining rows with zeros, mask `False`.
6. Symmetry check (`symmetry: "mirror_x"`): every Red element's `(x, y, h) → (W − x, y, 180 − h)` mirror must exist on the Blue side (spawns, base, flag stand). The wall set must also equal its own mirror (segment direction ignored, `[a, b]` == `[b, a]`). Use a small tolerance (`1e-5`).
7. Basic validity checks: spawns and stands inside map bounds, equal spawn counts for both teams.

This function can be written in NumPy—it runs once at load time, no `jit` needed. Convert to `jnp.asarray` at the end.

**Tests to write (`tests/test_arena.py`)**
- [ ] Empty map → `segment_mask` has exactly 4 `True`s.
- [ ] One box → 4 + 4 = 8 segments, box corners match.
- [ ] Shapes are always `(MAX_SEGMENTS, 4)` and `(MAX_SEGMENTS,)`, independent of segment count.
- [ ] Exceeding `MAX_SEGMENTS` raises error.
- [ ] Symmetric arena passes. Shifting one spawn by 0.5 m raises error.
- [ ] Intentionally asymmetric `ctf_open_v0` example fails symmetry check, passes once fixed.
- [ ] Two different arenas can be compiled and stacked with `jnp.stack` (identical shapes)—a prerequisite for training across different maps via `vmap`.

**Definition of done:** Tests pass. Optionally, inspect the map visually with a small `scratch/` script plotting segments, bases, and spawns via matplotlib.

---

## 0.7 — JaxMARL `mappo_rnn` study

**Setup (without polluting our environment)**
- JaxMARL may pin its own JAX version, so clone it **outside the project** (e.g., `~/refs/JaxMARL`) in a separate virtual environment.
- Locate the RNN MAPPO script under `baselines/MAPPO/` (filenames may vary by version, e.g., `mappo_rnn_mpe.py`). Also check RNN IPPO under `baselines/IPPO/` for comparison.
- Run it first on a small MPE environment (e.g., `simple_spread`). Lower env count and total steps if needed. Disable WandB (`WANDB_MODE=disabled` or config option).

**Questions to answer while reading** (save answers in `documents/notes/jaxmarl_notes.md`, we'll revisit in Phase 2)
1. How is the environment `vmap`ped? Where does auto-reset happen?
2. What is in the rollout `lax.scan` carry?
3. Where is the GRU hidden state reset on `done`? During rollout, during training, or both?
4. Where does the hidden state start during training (stored state at chunk start)?
5. Where is GAE computed, how with `lax.scan`, and in which direction?
6. Along which axis are minibatches split? Why isn't the time axis split?
7. How is the global state fed to the critic in MAPPO constructed, and how does it differ from IPPO?
8. Where are advantage normalization, gradient clipping, and the entropy coefficient?
9. Are `terminated` and `truncated` distinguished? (If not, note it—we'll need to handle it in Phase 2.)
10. Which methods and attributes are needed for our CTF env to conform to `MultiAgentEnv`? (`reset`, `step`, `observation_space`, `action_space`, `agents`...)

**Measurement**
- Record total training duration and SPS. Monitor GPU utilization and memory usage with `nvidia-smi`.
- Double the env count and observe how SPS changes.

**Definition of done:** Example trains to completion on our GPU with rising reward curve. All 10 questions answered in the notes file.

---

## 0.8 — PPO/GAE and first training piece

**Intuition first:** PPO says "push the policy toward actions that yielded good outcomes, but don't move too far in one update." GAE is a low-variance estimate of "how much better was this action than expected?", trading off between 1-step TD error (low variance, high bias) and full Monte Carlo return (high variance, low bias) via `λ`.

**Math (briefly)**
- δₜ = rₜ + γ·V(sₜ₊₁)·(1 − doneₜ) − V(sₜ)
- Âₜ = δₜ + γλ·(1 − doneₜ)·Âₜ₊₁ (computed backward from the end)
- Target value: Rₜ = Âₜ + V(sₜ)

**Tasks**
1. `src/deco_swarm/training/gae.py`: write `compute_gae(rewards, values, dones, last_value, gamma, lam)` with `lax.scan(..., reverse=True)`. Inputs have shape `(T, B)`.
2. In tests, compute the same with a plain NumPy `for` loop and compare with `np.testing.assert_allclose`.
3. Additional test cases:
   - [ ] `λ = 0` → Â = δ (pure TD).
   - [ ] `λ = 1`, no `done` → Â + V = discounted return.
   - [ ] If there is a `done` in the middle, rewards from the next episode do not leak into the previous one.
4. Thought question: Why is zeroing the value with `(1 − done)` wrong on `truncated` (timeout)? What is the right behavior? Note the answer—it's a Phase 2 topic, but know where the formula changes.

**Definition of done:** GAE tests pass and you can explain how your GAE matches JaxMARL's.

---

## 0.9 — `SIM_CONTRACT.md` v0 draft

Before starting Phase 1, write the simulation's "external face"—no code, just the contract. The viewer, training, and future visual-engine export will rely on this doc.

**Contents**
- **Version:** `v0`. Bump on any change to observation or action schema. Checkpoints will store this version.
- **Units and coordinate system:** meters, seconds, degrees. Origin at bottom-left, `+x` right, `+y` up, angle counter-clockwise from `+x`.
- **Timing:** 60 Hz physics, 10 Hz decisions (`action_repeat = 6`).
- **Action space:** move (5: stop/fwd/back/left/right) × turn (3: left/none/right), multi-discrete. Laser `fire` action will be added in Phase 3 (bumping version).
- **Observation schema:** per-ray `[dist/range, class one-hot (8), carrier bit]`, ego bearings (own base, enemy stand: each `cos, sin, dist`), self-state fields. Write the total size formula.
- **Agent ordering:** `agents = ["red_0", "red_1", ..., "blue_0", ...]`. Team axis and agent index in arrays follow this order.
- **Episode end:** `terminated` (capture) and `truncated` (timeout) returned separately.

**Definition of done:** Document exists as `documents/SIM_CONTRACT.md` in the repo and does not conflict with `observation.json` from 0.4.

---

## Phase 0 Gate (do not move to Phase 1 until all are checked)

- [ ] `jax.devices()` shows GPU on both laptops and environments are pinned with `uv.lock`.
- [ ] `pytest` passes: smoke, config, arena, and GAE tests.
- [ ] All `null`s under `configs/` match the "Open Points" list.
- [ ] JaxMARL MAPPO-RNN example trains on our GPU; SPS and memory noted.
- [ ] `documents/notes/jaxmarl_notes.md` answers the 10 questions.
- [ ] `documents/SIM_CONTRACT.md` v0 is written.
- [ ] Can answer the four questions in 0.3 without looking at code.

## Notes Carried Forward to Phase 1

- The point-mass SPS benchmark in 0.3-C gives a lower-bound intuition for Phase 1's SPS target.
- The `Arena` PyTree from 0.6 becomes the static part of `EnvState`.
- Question 10 in 0.7 is the checklist for Phase 1's `MultiAgentEnv` interface.
