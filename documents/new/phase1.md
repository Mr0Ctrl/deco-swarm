# Phase 1: Minimal CTF Simulation + Viewer (Detailed Plan)

> Parent plan: [`roadmap.md`](roadmap.md) → Phase 1. Interface contract: [`../SIM_CONTRACT.md`](../SIM_CONTRACT.md).
> **Goal:** A human-playable 2D CTF running in thousands of parallel copies on GPU. No laser yet; it arrives in Phase 3.
> **Duration:** ≈2–3 weeks. Sub-phases are implemented in order, each as a separate commit.
> **Workflow:** Each sub-phase has an **output**, **tests**, and a **definition of done**.

---

## Core Rules for This Phase

1. **No Python `if`, `for`, or dynamic shapes inside the sim.** Use `jnp.where`, masks, lookup tables, and `lax.scan` instead (0.3).
2. **Every function is written for a single arena.** Batching is done externally with `vmap`.
3. **Units are meters, seconds, and degrees.** `+y` is up, angles are measured counter-clockwise from `+x`. Pixels are only used in the viewer.
4. **Numeric values come from config.** Never hardcode constants in code (only exception: numerical epsilons like `1e-6`).
5. **Order of one physics tick:** `kinematics` → `collision` → `rules`. One decision step consists of `action_repeat = 4` ticks.

---

## Overview

| # | Sub-phase | File | Output | Est. duration |
| :--- | :--- | :--- | :--- | :--- |
| 1.1 | Kinematics | `sim/kinematics.py` | action → movement and rotation | 0.5 day |
| 1.2 | Collision | `sim/collision.py` | wall sliding, agent-agent push-apart | 1–2 days |
| 1.3 | Raycast | `sim/raycast.py` | per-ray distance, class, carrier bit | 2 days |
| 1.4 | Game rules | `sim/state.py`, `sim/rules.py` | `EnvState`, flag pickup, capture, dropped flag | 2 days |
| 1.5 | Env | `envs/ctf_env.py` | `reset`/`step`, observation (916), reward, auto-reset | 2 days |
| 1.6 | Viewer | `rendering/viewer.py` | pygame, keyboard play, ray visualization | 1–2 days |
| 1.7 | SPS + determinism | `tests/`, `scratch/` | SPS at 4096 envs, same seed same result | 0.5 day |

---

## 1.1 Kinematics

**Goal:** Convert `[move, strafe, turn, fire]` action into one tick (1/60 s) of movement and rotation. No collision in this step.

**Tasks**
- `decode_actions(actions)`: converts actions into `(fwd, left, turn, fire)` via lookup table.
- `integrate(pos, heading_deg, actions, alive, body, dt)`:
  - rotation applied first, angle kept in `[0, 360)`
  - movement applied next
  - diagonal movement normalized
  - dead agents stay put

**Tests (`tests/test_kinematics.py`)**
- [ ] Moving forward at 0° moves in `+x`. Moving forward at 90° moves in `+y`.
- [ ] Strafing left at 0° moves in `+y`.
- [ ] Diagonal movement is no faster than single-axis movement.
- [ ] Turning left is counter-clockwise and wraps at 360°.
- [ ] Dead agent does not move.
- [ ] Works with `jit(vmap(...))` at shape `(B, N, ...)`.

**Definition of done:** Tests pass.

---

## 1.2 Collision

**Goal:** Prevent agents from penetrating walls, make them slide along walls on contact, and keep them from overlapping each other.

**Why it matters:** Without sliding, agents stick to walls and learning becomes difficult. This function runs for all agents × all segments on every tick, so most of the SPS budget is spent here.

**Method**
1. **Circle–segment:** Find the closest point on the segment to the agent center (projection + `clip(t, 0, 1)`). If distance `d < r`, push the agent outward along the normal by `r − d`. Because the push is purely along the normal, the tangential component is preserved and **sliding emerges naturally**.
2. **Vectorized computation:** Compute the `(N, S)` distance matrix in one shot. Rows outside `segment_mask` are ignored (`jnp.where`).
3. **Corners:** Two walls can push simultaneously. Repeat `collision_iterations = 2` times (`lax.fori_loop` or a small Python loop, since the count is static).
4. **Agent–agent:** Use an `(N, N)` distance matrix. If overlap `2r − d > 0`, push both agents apart equally. Dead agents and self-pairs are masked out.
5. **Tunneling check:** Max movement per tick is 9 m/s × 1/60 s = 0.15 m, while agent radius is 0.5 m. An agent cannot pass through a wall in one tick. If speed or tick rate changes, re-verify this ratio—add a test for it.

**Tests (`tests/test_collision.py`)**
- [ ] Agent moving perpendicular to a wall stops at exact distance `r`.
- [ ] Agent moving at 45° into a wall slides along it (tangential velocity non-zero).
- [ ] Agent entering an inner corner penetrates neither wall.
- [ ] Masked (padding) segments do not push agents.
- [ ] Two overlapping agents separate symmetrically.
- [ ] Dead agents are not pushed and push no one.
- [ ] After 1000 ticks of random movement in `ctf_pillars`, no agent is outside the map and none is closer than `r − 1e-3` to any wall.
- [ ] `linear_speed_mps / tick_hz < radius_m` (tunneling guard).

**Definition of done:** Tests pass.

---

## 1.3 Raycast

**Goal:** Cast `ray_count = 90` rays per agent and find what each ray hits first: distance, class, and whether the hit object is carrying a flag. This produces the 900 observation values.

**Method**
- Ray angles: `heading + linspace(−fov/2, +fov/2, R)`.
- **Ray–segment:** Parametric intersection. Require `t > 0` on ray and `0 ≤ u ≤ 1` on segment. Masked segments have distance `inf`.
- **Ray–circle:** Used for agents (`radius_m`), flags (`flags.radius_m`), and bases (base radius). Only **entry from outside** counts. Thus if a ray starts inside a circle, it does not see that circle—an agent inside its own base does not see the base, but still sees the flag inside it. Self-occlusion is prevented by the same rule.
- For each ray, pick the smallest distance across all candidates (`argmin`). Rays hitting nothing get class `none` and distance `max_range_m`.
- **Team-relative classes:** `ally/enemy`, `own_flag/enemy_flag`, `own_base/enemy_base`, determined relative to the viewing agent's team.
- Dead agents are invisible to rays.
- Outputs: `dist (N, R)`, `cls (N, R) int`, `carrier (N, R) bool`.

**Decision (to document in `SIM_CONTRACT`):** Bases and flags stop rays. Rays see them via the "entry from outside" rule.

**Tests (`tests/test_raycast.py`)**
- [ ] Agent facing a wall 10 m ahead measures ~10 m on center ray with class `wall`.
- [ ] Ray pointing into empty space has distance `max_range_m` and class `none`.
- [ ] If an agent stands in front of a wall, the closer one (agent) wins.
- [ ] What looks like `ally` to a Red agent looks like `enemy` to a Blue agent.
- [ ] Agent inside its own base does not see the base, but sees the flag.
- [ ] Dead agents are invisible.
- [ ] Ray hitting a flag carrier has `carrier = True`.
- [ ] Works at shape `(N, R)` and under `vmap`.

**Definition of done:** Tests pass.

---

## 1.4 Game Rules

**Goal:** Define `EnvState` and implement per-tick CTF rules per FTW. Laser and respawn arrive in Phase 3, though their state fields are already included.

**`EnvState` (`sim/state.py`, NamedTuple)**
```
pos            (N, 2)   heading_deg   (N,)
alive          (N,)     respawn_timer (N,)     tag_cooldown (N,)   # Phase 3
flag_pos       (2, 2)   flag_state    (2,)  int  0 = home, 1 = carried, 2 = stray
flag_carrier   (2,)  int (-1 = none)           stray_timer  (2,)
score          (2,)  int                       step         ()   int
```
`arena` (`Arena` from 0.6) is not inside state; it is passed alongside and shared via `in_axes=None` in `vmap`.

**Rules in one tick (in order)**
1. **Carried flag** follows the carrier's position.
2. **Pickup:** If enemy flag is `home` or `stray` and an alive, non-carrying agent comes within `radius_m + flag_radius`, it picks up the flag. If multiple candidates qualify, the closest wins.
3. **Return:** A teammate touching their own `stray` flag immediately returns it to base.
4. **Auto-return:** If `stray_timer ≥ flag_auto_return_s`, the flag returns to base.
5. **Capture:** If a carrier is inside its own base circle and (when `requires_own_flag_at_home`) its own flag is `home`, team gets `score += 1` and the carried flag returns to enemy base.
6. **Events:** Record `picked_up`, `returned`, and `captured` booleans per agent for rewards and logging.

In Phase 1, `stray` flags do not occur during normal play because there is no laser to tag carriers yet. The logic is written now and tested with hand-crafted states. Phase 3 only needs to add the trigger (dropping the flag when tagged).

**Tests (`tests/test_rules.py`)** (each test uses a small hand-crafted state)
- [ ] Agent touching enemy flag picks it up. Touching own `home` flag changes nothing.
- [ ] If two candidates touch simultaneously, only the closest picks it up.
- [ ] Carried flag moves with the carrier.
- [ ] Carrier returning to base scores and enemy flag returns to stand.
- [ ] No capture if own flag is not `home`.
- [ ] Teammate touching own `stray` flag returns it to base. Enemy touching it picks it up.
- [ ] `stray` flag returns to base after `flag_auto_return_s`.
- [ ] Event flags are `True` on the exact right agents.

**Definition of done:** Tests pass.

---

## 1.5 Env

**Goal:** Combine the pieces into a JaxMARL-like interface. Phase 2 training code will only see this interface.

**Interface (`envs/ctf_env.py`)**
```python
env = CTFEnv(configs, arena)
obs, state = env.reset(key)                      # obs: (N, 916)
obs, state, reward, terminated, truncated, info = env.step(key, state, actions)  # actions: (N, 4)
env.agents          # ["red_0", "red_1", "blue_0", "blue_1"]
env.obs_size        # 916
env.action_dims     # (3, 3, 3, 2)
```
JaxMARL's `{"agent_0": ...}` dict format will be added as a thin wrapper in Phase 2. Core functions operate on arrays.

**Tasks**
1. **`reset`:** Shuffle spawns inside `spawn_mask` with `key`, pick the first `team_size`. Flags `home`, score 0, `step` 0.
2. **`step`:** Run `kinematics → collision → rules` for `action_repeat` ticks via `lax.scan` (or `fori_loop`). OR events across ticks. Then `step += 1`.
3. **Observation:** Per `SIM_CONTRACT`: `rays (900) + ego (6) + self (10) = 916`, all ego-centric and team-relative.
4. **Reward:** Apply event weights from `environment.rewards` config. `win_reward` to winning team at match end. Exact weights tuned in Phase 2; only the mechanism is built here.
5. **Termination:** `terminated = step ≥ max_steps` or (if `score_limit` is non-null) `score ≥ score_limit`. `truncated` always `False`.
6. **Auto-reset:** If episode ended, perform a fresh `reset` inside the same `step` call and return the new observation (using `jnp.where`, like JaxMARL). Final info of the finished episode remains in `info`.

**Tests (`tests/test_env.py`)**
- [ ] `reset` and `step` return expected shapes (`obs (N, 916)`, `reward (N,)`).
- [ ] Distances and bearings in observation lie in `[-1, 1]`. No NaNs.
- [ ] **Symmetry test:** From a symmetric initial state, `red_0`'s observation equals `blue_0`'s—proving team-relative observations are constructed properly.
- [ ] At `max_steps`, `terminated = True` and state auto-resets.
- [ ] On a hand-crafted capture step, scoring team gets positive reward and opponent gets none.
- [ ] `jit(vmap(env.step))` works across 64 envs.

**Definition of done:** Tests pass.

---

## 1.6 Viewer

**Goal:** Visually inspect the sim and play via keyboard. Most rule bugs show up here rather than in unit tests.

**Dependency:** `uv add pygame` (viewer only; sim code does not import it).

**Tasks (`rendering/viewer.py` + `scripts/play.py`)**
- World → screen transform: `px = (x − cam_x) · ppm · zoom + W/2`, `py = H/2 − (y − cam_y) · ppm · zoom`. `y` is flipped on screen.
- Draw walls, bases, flags (colored by state), agents (team color + heading line), and score/time HUD.
- `R` key toggles the selected agent's rays, colored by hit class.
- **Human mode:**
  - `W/S`: forward/back
  - `A/D`: strafe
  - `←/→`: turn
  - `Tab`: switch controlled agent
  - other agents stand still or take random actions
- Decision step at 15 Hz, rendering at 60 FPS. `env.step` is `jit`-compiled, single env.
- Memory: launch viewer with `XLA_PYTHON_CLIENT_PREALLOCATE=false`.

**Manual checklist**
- [ ] Wall sliding looks natural, no snagging on corners.
- [ ] Flag pickup, carrying, and capture work; score increments.
- [ ] Rays stop at walls, agents, and flags with the right classes.
- [ ] `+y` up: pressing `W` when facing 90° moves the agent upward on screen.

**Definition of done:** Both maps (`ctf_open`, `ctf_pillars`) are playable in the viewer.

---

## 1.7 SPS + determinism

**Goal:** Measure that the sim is fast enough for training and reproducible.

**Tasks**
- **SPS (`scratch/sps.py`):** 128 steps across 4096 envs with `jit(vmap(step))` and `lax.scan` using random actions. `SPS = 4096 · 128 / elapsed` (excluding first compile). Measure at 1024, 4096, and 8192 envs. Record alongside the 0.3 point-mass benchmark.
- If SPS is low, raycast is the first suspect: `N × R × (S + objects)` evaluations. Consider lowering `ray_count` or simplifying ray–segment intersection if needed.
- **Determinism test (`tests/test_determinism.py`):** Run two 200-step rollouts with the same `key`. All state leaves must be bit-identical (with XLA flag active in `conftest.py`). Different keys must produce different results.

**Definition of done:** SPS recorded. Determinism test passes.

---

## Phase 1 Gate (do not move to Phase 2 until all are checked)

- [ ] Kinematics, collision, raycast, rules, and env tests pass.
- [ ] Both maps are playable in the viewer.
- [ ] SPS at 4096 envs measured and recorded.
- [ ] Same seed produces identical results.
- [ ] `SIM_CONTRACT.md` matches implementation. Raycast decision added; version bumped if anything changed.

## Notes Carried Forward to Phase 2

- 4500 steps may be too long for early learning. Initial Phase 2 experiments can use shorter episodes or `score_limit: 1` (pure config change).
- Reward weights (FTW: win/draw/loss + events) will be tuned in Phase 2.
- JaxMARL-style dict wrapper, GRU hidden-state reset on `done`, and minibatching arrive in Phase 2 alongside training code.
