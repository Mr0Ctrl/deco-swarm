# Integration Decisions: `main` + `mozkaya_new`

> **Goal:** Make the key architectural decisions together before merging the two branches into a shared `integration` branch.
> **How to fill this out:** Under each question, both sides' current state is described. Fill in the **Decision** line and add a **Note** if needed. Mark any disagreements so we can resolve them together.

---

## Background

Both branches diverged from the same initial commit (`abcec45`) and progressed in parallel. The config files from `main` (`agent`, `environment`, `simulation`, `render`, `maps/`) were taken as the **shared baseline** in `mozkaya_new`, converted to meters (20 px = 1 m), and updated to match FTW rules. The code was written separately.

### What is in `mozkaya_new` (quick tour)

```
src/deco_swarm/
├── config/     schema.py (nested frozen dataclasses), loader.py (strict YAML loader),
│               arena.py (map → fixed-shape Arena PyTree + symmetry check)
├── sim/        kinematics.py, collision.py, raycast.py, state.py (EnvState), rules.py (FTW rules)
├── envs/       ctf_env.py (CTFEnv: reset/step/obs/reward/auto-reset)
├── rendering/  viewer.py (pygame)
└── training/   gae.py (GAE, lax.scan reverse)
scripts/play.py           play with keyboard
scratch/sps.py            speed benchmark
documents/SIM_CONTRACT.md external sim interface (units, action, observation, step output), currently v1
documents/new/            roadmap + phase plans (phase0, phase1, phase2)
tests/                    70 tests
```

**Env interface (the single surface seen by training code):**
```python
env = CTFEnv(configs, arena)
obs, state = env.reset(key)                     # obs: (N, 1010) float32
obs, state, reward, terminated, truncated, info = env.step(key, state, actions)  # actions: (N, 4) int
```
- `reset` picks spawn points **randomly** using `key`.
- `step` runs 4 physics ticks: kinematics → collision → rules.
- Reward: capture is zero-sum (scoring team +, opponent −). Flag pickup and return are individual. At match end, winner +, loser −.
- When an episode ends, a new match starts automatically within the same `step` (**auto-reset**). The finished match's score stays in `info`.
- Everything is pure functions, so thousands of envs run in parallel via `jit(vmap(env.step))`.

### Comparison

| | `main` | `mozkaya_new` |
| :--- | :--- | :--- |
| Sim | kinematics, collision, 2-layer raycast, FTW rules, **laser + respawn + flag drop** | kinematics, collision, 3-group raycast, FTW rules. **No laser** (state fields and dropped flag logic ready) |
| Env interface | `step_world`: state + observation + events. No reward function, fixed spawns | `CTFEnv` (above) |
| Viewer | 60 FPS, camera pan/zoom/follow, laser beam drawing | 15 Hz, fixed camera, selected agent's rays, HUD |
| Config | YAML, in-code defaults | YAML (meters), strict validation, map symmetry check |
| Tests | 21 | 70 (including determinism and observation symmetry) |
| SPS (RTX 4060, ctf_pillars, 4096 envs, same benchmark) | ~0.37M decision steps/s (6 ticks, with laser) | ~0.63M decision steps/s (4 ticks, no laser) |
| Docs | `documents/01–06` updated | `documents/SIM_CONTRACT.md`, `documents/new/`. Old `01–06` moved under `documents/previous/` |

**Merge simulation:** At the git level there are very few conflicts—only `configs/*.yaml` (4 files) and `tests/test_raycast.py` conflict. However, because both sides use different folder layouts, a plain merge would leave **two parallel sims** in the same repo. That's why we need to make the decisions below first.

---

## A. Core Decisions

**A1. Which codebase will be the foundation of the integration?** (`main` / `mozkaya_new` / module-by-module mix)
- `main`'s strengths: laser, respawn, and flag drop are ready; viewer is more advanced.
- `mozkaya_new`'s strengths: training-ready env interface (rewards, auto-reset, random spawns), strict config, more tests. ~1.7× faster per tick in benchmarks, mainly because collisions are computed vectorized across all segments at once rather than sequentially.
- Decision: Combine them module by module. Examine the pros and cons of both based on the answers below and merge them into one branch.
- Note: Applied (`integration` branch). Base: `mozkaya_new`'s env/config/rules/collision code. From `main`: laser + respawn + flag drop (`src/sim/laser.py`), `collided`, 5-layer viewer + camera, `play.py` features, observation layout.

**A2. Which pieces will be ported from the non-base side?** (e.g., laser, respawn, flag drop, viewer camera, `collided` flag, env interface, strict config...)
- Decision: Derive this from the answers to the questions below.
- Note:

**A3. Do we freeze adding new sim features until integration is complete?** (yes / no, duration)
- Decision: Yes.
- Note:

---

## B. Game and Sim Contract

**B1. Units and axes**
- `main`: pixels, `+y` down (screen layout). Camera uses world units directly as pixels.
- `mozkaya_new`: meters/seconds/degrees, `+y` up, angles counter-clockwise from `+x`. Pixels only exist in the viewer (`render.camera.pixels_per_meter: 20`). Viewer flips `y` when drawing. Config keys encode units (`radius_m`, `linear_speed_mps`, `cooldown_s`). Shared configs were already converted to meters this way.
- Decision: `mozkaya_new` system, bottom-left `(0, 0)`.
- Note:

**B2. Action space**
- `main`: `[move(5: none/fwd/back/left/right), turn(3), fire(2)]` = 30 combinations. Only one move direction can be chosen; forward + strafe cannot be combined.
- `mozkaya_new`: `[fwd/back(3), strafe(3), turn(3), fire(2)]` = 54 combinations. Like FTW, forward and strafe are independent. Diagonal speed is normalized.
- Decision: Like `mozkaya_new`, 54 combinations.
- Note:

**B3. Decision rate and match duration**
- `main`: `action_repeat: 6` → 10 Hz, `max_steps: 1800` → 3 min.
- `mozkaya_new`: `action_repeat: 4` → 15 Hz, `max_steps: 4500` → 5 min. Same as FTW: 15 decisions/s, 4 tick repeat, 5 min = 4500 steps. Planned to be shortened via config in early training experiments.
- Decision: `action_repeat: 6`, `max_steps: 4500`.
- Note: Conflicted with "180 s duration" in B4 (at 6 ticks, 4500 steps = 450 s). 180 s was chosen: `action_repeat: 6`, `max_steps: 1800`.

**B4. How does a match end?**
- `main`: first team to `score_limit: 3` wins, or time runs out.
- `mozkaya_new`: `score_limit: null`, i.e., time only (FTW has no score limit, draws possible). Code also supports a numeric `score_limit`.
- Decision: Both. `score_limit: 3`, duration 180 s.
- Note: Applied: `score_limit: 3`, `max_steps: 1800` (10 Hz × 180 s).

**B5. Is timeout counted as `terminated` or `truncated`?**
- `main`: score limit → `terminated`, timeout → `truncated`.
- `mozkaya_new`: timeout → `terminated`, `truncated` is always `False`. Reason: remaining time is in the observation and the match truly ends at 5 minutes, so zeroing the value in GAE is correct (`documents/SIM_CONTRACT.md`).
- Decision: Follow `main`.
- Note: Since remaining time is not in the observation, this is the right choice. See `SIM_CONTRACT` → "Note for training" for bootstrapping.

**B6. Raycast layout**
- `main`: 2 layers, 12 values per ray. Layer 1: solid objects (wall/agent). Layer 2: flag and base; visible if nothing solid is in front. Also includes each ray's fixed angle (`rel_cos`, `rel_sin`).
- `mozkaya_new` (`SIM_CONTRACT` v1): same idea, 3 groups, 11 values per ray: solid `[d, wall, ally, enemy, carrier_bit]` + flag `[d, own, enemy]` + base `[d, own, enemy]`. No fixed angle info since ray index already determines angle. Adopted from `main` (in the initial version bases blocked rays, hiding agents inside).
- Decision: No need for angles. Follow `mozkaya_new`. Carrier bit also seems unnecessary—it can be inferred elsewhere.
- Note: Applied: 10 values per ray (solid 4 + flag 3 + base 3). Observation 909, `SIM_CONTRACT` v2.

**B7. When an agent is inside a circle (base, flag), does it see that circle?**
- `main`: yes, at distance 0.
- `mozkaya_new`: no. A circle is only seen when the ray enters from outside (this rule also hides the agent from itself). An agent inside its own base does not see the base, only the flag inside it.
- Decision: Follow `main`.
- Note:

**B8. Is a carried flag visible in rays?**
- `main`: visible on top of the carrier. Only the carrier itself cannot see it.
- `mozkaya_new`: flag is not visible. If a ray hits an agent carrying a flag, the "carrier" bit in the solid group becomes 1.
- Decision: Follow `main`; we removed the carrier bit.
- Note:

**B9. Should observations include bearing and distance to targets?**
- `main`: no. Targets are found only via rays.
- `mozkaya_new`: yes. `[cos, sin, distance/map_diagonal]` to own base and enemy flag (current position even if carried or dropped), relative to agent heading. 6 values total. Not in FTW (pixels only). Expected to speed up learning; effect can be measured in Phase 6 via ablation.
- Decision: Follow `main`.
- Note:

**B10. Self-state fields in observation**
- `main` (9 values): previous action (4), carrying flag, own flag at base, enemy flag at base, in own base, cooldown.
- `mozkaya_new` (14 values):
  - carrying flag
  - own flag status, one-hot (at base / carried / dropped)
  - enemy flag status, same
  - waiting for respawn
  - cooldown
  - remaining time
  - previous action (4: `fwd, left, turn ∈ {−1, 0, 1}`, `fire ∈ {0, 1}`, taken from `main`)
- Total observation in `mozkaya_new`: 90 × 11 + 6 + 10 + 4 = **1010**.
- Decision: Follow `main` for now; we can change it later if needed.
- Note:

---

## C. Laser and Respawn

**C1. Hits to tag?**
- `main`: 1 hit.
- `mozkaya_new`: no laser yet. Config has `hits_to_tag: 1`. FTW had shields (multiple hits) but the paper didn't specify the count.
- Decision: 1 hit. No shields or similar for now.
- Note:

**C2. Laser range and cooldown duration**
- Both sides read from config. Current values: 250 px = **12.5 m** and **0.8 s**. Neither is specified in FTW; our choice.
- Decision: Continue with current values.
- Note:

**C3. Can a flag carrier fire? Are there field restrictions?**
- `main`: carrier can fire, no field restrictions.
- `mozkaya_new`: config has `carrier_can_fire: true`, no field restrictions. Same in FTW (there is a reward event "I tagged opponent with the flag").
- Decision: Yes, can fire, and no field restrictions.
- Note:

**C4. Respawn location and duration**
- `main`: team's fixed spawn point, 2.5 s.
- `mozkaya_new`: not yet implemented. Config has `respawn_s: 2.5`. Spawns are picked randomly from the masked spawn list in `reset`; the same could be used for respawn.
- Decision: Follow `main`.
- Note:

**C5. Will there be spawn protection after respawning?** (Not specified in FTW.)
- Neither side has it.
- Decision: None.
- Note:

**C6. Keep laser disabled during initial training stage (opponent-free tasks)?** (`laser.enabled: false`)
- In `mozkaya_new`'s Phase 2 plan, the first task is **1v0**: no opponents, pick up the flag and bring it to base. Laser is not needed.
- Decision: Yes, keep it disabled.
- Note: `agent.tagger.enabled: false`. To test in the viewer: `scripts/play.py --laser`.

---

## D. Repo and Tooling

**D1. Package layout**
- `main`: `src/{configs,sim,rendering}`, `src/__init__.py` at root, imports `from src.sim import ...`.
- `mozkaya_new`: `src/deco_swarm/{config,sim,envs,rendering,training,models,eval}`, imports `from deco_swarm.sim import ...`. Editable package installed via `uv`, so tests and scripts can import from anywhere. Placed under project name because generic names like `sim` and `configs` could collide with other packages.
- Decision: Follow `main`.
- Note: `src/{configs,sim,envs,rendering,training,models,eval}`, imports `from src.sim import ...`. `[tool.uv.build-backend] module-name = "src"` in `pyproject.toml` so it works with `uv`.

**D2. Dependency management**
- `main`: `requirements.txt`.
- `mozkaya_new`: `uv` + `pyproject.toml` + `uv.lock`. Python 3.12, `jax[cuda12]`, `flax`, `optax`, `numpy`, `pyyaml`, `pygame`. `pytest` as dev dependency. Versions pinned in `uv.lock`; both laptops get the exact same environment via `uv sync`.
- Decision: Follow `mozkaya_new`.
- Note:

**D3. Map folder name**
- `main`: `configs/maps/`.
- `mozkaya_new`: `configs/arenas/` (same two maps, in meters).
- Decision: Use `maps/`.
- Note:

**D4. Config validation**
- `main`: Unknown keys are ignored. Missing fields or missing files fall back to in-code defaults.
- `mozkaya_new`: strict.
  - Unknown key, missing key, wrong type, or `null` on a required field → error. Message includes full path, e.g., `agent.body: unknown keys ['radius_mm']`.
  - No in-code defaults. Reason: unit migration—if `radius` → `radius_m` is changed in YAML without updating code, a lenient loader would silently use the old pixel value (`10.0`).
  - Maps are checked for 180° rotational symmetry and validity (bounds, spawn count) on load.
- Decision: Follow `mozkaya_new`.
- Note:

**D5. Viewer**
- `main`: 60 FPS rendering, camera pan/zoom/follow, laser beam drawing, 5-layer renderer.
- `mozkaya_new`: decision-rate (15 Hz) rendering, fixed camera + zoom. Draws selected agent's rays: solid hits as lines, flags and bases as dots. What's on screen matches exactly what the agent sees. HUD shows score, time, and selected agent. Playable via keyboard, `Tab` switches agent, other agents can stand still or move randomly.
- Decision: Follow `main`.
- Note:

**D6. Where should `play.py` live?**
- `main`: root directory.
- `mozkaya_new`: `scripts/play.py` (`uv run python scripts/play.py --map ctf_pillars --others random`).
- Decision: `scripts/play.py`.
- Note:

**D7. Are there conflicts between updates in `documents/01–06`** (`main`: "finalized DeepMind obs and ruleset") and `SIM_CONTRACT.md` / `documents/new/`? Which document is authoritative?
- Authoritative documents in `mozkaya_new`:
  - `documents/SIM_CONTRACT.md`: interface
  - `documents/new/roadmap.md`: phases
  - `documents/new/phase0.md`, `phase1.md`, `phase2.md`: detailed plans
- Old `01–06` docs were moved under `documents/previous/`.
- Decision: No conflict. Use this document as the reference.
- Note:

---

## E. Collaboration Workflow

**E1. Branch flow:** everyone creates feature branches from `main` and merges via PR / other
- Decision: Yes, exactly like that.
- Note:

**E2. PR review:** does the other person approve every PR?
- Decision: Yes.
- Note:

**E3. Do changes to `SIM_CONTRACT.md`** require both people's approval? (If observation or action changes, old checkpoints stop working, which is why the doc tracks a version number.)
- Decision: Yes.
- Note:

**E4. CI:** should `pytest` run on CPU in GitHub Actions? (GPU test is skipped if no GPU is present.)
- Decision: Not needed.
- Note:

**E5. Who does the integration? Who makes the merge commit, and who reviews the PR?**
- Decision: I'm doing it right now. Whoever is available makes the merge commit. We'll review each other's PRs.
- Note:

**E6. Division of work after integration** (e.g., training infrastructure / laser + viewer / maps and bots)
- Phase 2 plan in `mozkaya_new` (`documents/new/phase2.md`):
  - 2.1 experiment configs
  - 2.2 env additions
  - 2.3 network
  - 2.4 PPO
  - 2.5 logging + checkpoints
  - 2.6 1v0 training
  - 2.7 GRU
  - 2.8 AI watch mode
- Decision: We'll handle this ourselves, no need to specify upfront.
- Note:

---

## Next Steps (after decisions are made)

1. Commit + push latest changes on both branches.
2. Create the `integration` branch from the base branch. Merge the other branch with `--no-ff` so both commit histories are preserved.
3. Resolve conflicts and parallel modules according to the decisions in this document.
4. Port remaining pieces as separate commits with tests.
5. Run all tests, SPS benchmark, and viewer check.
6. Open and review the `integration` → `main` PR.
