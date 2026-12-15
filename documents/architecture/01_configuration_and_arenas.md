# 01. Configuration Philosophy & 2D Arena Design

**Navigation:** [Index](../README.md) | **Next:** [02. Simulation & Perception](02_simulation_and_perception.md)

---

## 1. Why Data-Driven Configuration?

In reinforcement learning, small changes to movement speed, sensor range, episode length, or reward weights can dramatically alter emergent behavior. Hard-coding these numbers inside physics or training loops makes experiments slow, error-prone, and difficult to reproduce.

DECO-SWARM v2 separates **mechanics** from **parameters**:
- **Safe Code Defaults:** Every subsystem defines sensible fallback defaults in typed dataclasses (`src/configs/schema.py`) so components can be instantiated in isolation during unit tests.
- **Declarative Overrides:** Human-readable YAML configuration files override those defaults at startup, grouped cleanly by domain (`agent`, `simulation`, `environment`, `render`, `train`, `curricula`, `experiments`, and `maps`).
- **Explicit Precedence:** Runtime CLI arguments (e.g., `--exp`, `--map`, `--curriculum`, `--resume`, `--init-from`, `--live-agent`) take highest priority, followed by experiment overrides (`configs/experiments/*.yaml`), base YAML files, and finally code defaults.

> [!TIP]
> All YAML configs are parsed **once** at startup into frozen, immutable, JAX-PyTree-compatible dataclasses (`src/configs/loader.py`). Config files are never read inside compiled JAX step loops.

---

## 2. The Five Configuration Domains

DECO-SWARM v2 uses **metric world units** (`meters`, `seconds`, `degrees`) inside physics and RL, converting to pixels only inside the optional viewer (`pixels_per_meter = 20.0`).

### 2.1 Agent Body, Perception & Laser Tagger (`configs/agent.yaml`)
Controls the physical footprint, movement limits, panoramic sensor, and laser tagger of each agent:

| Parameter | Baseline Value | Units | Purpose |
| :--- | :--- | :--- | :--- |
| `body.radius_m` | `0.5` | m | Circular hitbox radius used for wall and entity collisions |
| `body.linear_speed_mps` | `9.0` | m/s | Top forward, backward, and strafe speed |
| `body.angular_speed_dps` | `200.0` | deg/s | Maximum rotation speed around the agent's center |
| `perception.ray_count` | `90` | rays | Number of evenly spaced rays across the field of view |
| `perception.fov_deg` | `120.0` | deg | Total angular span centered on the agent's heading |
| `perception.max_range_m` | `10.0` | m | Cutoff distance beyond which rays report no hit |
| `tagger.enabled` | `true` | bool | Enables laser firing (often `false` in `1v0` navigation tasks) |
| `tagger.range_m` | `8.0` | m | Maximum forward laser beam reach |
| `tagger.cooldown_s` | `0.8` | s | Reload cooldown after firing |
| `tagger.hits_to_tag` | `1` | hits | Single-hit instant tag (no shield) |
| `tagger.carrier_can_fire` | `true` | bool | Whether a flag carrier may fire the laser |

### 2.2 Physics Simulation (`configs/simulation.yaml`)
Controls numerical stability, collision accuracy, and static GPU array capacities:

| Parameter | Baseline Value | Units | Purpose |
| :--- | :--- | :--- | :--- |
| `physics.tick_hz` | `60.0` | Hz | Fixed integration step ($\Delta t = 1/60\text{ s}$) |
| `physics.collision_iterations` | `2` | passes | Repeated push-out iterations per tick to resolve tight corners cleanly |
| `physics.max_segments` | `64` | segments | Static padded wall-segment capacity across all maps in a batch |
| `physics.max_team_size` | `5` | agents | Maximum agents per team for fixed-shape array allocation |

### 2.3 Episode Horizon, Rules & Rewards (`configs/environment.yaml`)
Controls the RL Markov Decision Process (MDP) cadence, CTF rules, and shaping incentives:

| Parameter | Baseline Value | Units | Purpose |
| :--- | :--- | :--- | :--- |
| `episode.max_steps` | `1800` | macro-steps | Episode truncation limit (`180 s` at `10 Hz`) |
| `episode.action_repeat` | `6` | substeps | `60 Hz` physics ticks executed per `10 Hz` decision |
| `episode.team_size` | `2` | agents/team | Active team size (`1` for `1v0` nav, `2` for `2v2` CTF) |
| `episode.score_limit` | `3` | captures | Captures needed to win (`terminated`); `null` = time limit only |
| `episode.opponents` | `active` | mode | `active` (full CTF) or `none` (Blue agents stay dead for `1v0` nav) |
| `rules.requires_own_flag_at_home` | `true` | bool | DeepMind FTW rule: own flag must be at home stand to score |
| `rules.flag_auto_return_s` | `15.0` | s | Time before an untouched stray flag auto-returns to base |
| `rules.respawn_s` | `2.5` | s | Respawn delay after being tagged |
| `rewards.capture_reward` | `10.0` | reward | Zero-sum capture bonus (`+` scoring team, `-` conceding team) |
| `rewards.win_reward` | `20.0` | reward | Zero-sum match win/loss terminal bonus (`0` on draw) |
| `rewards.pickup_reward` | `1.0` | reward | Individual bonus for picking up the enemy flag |
| `rewards.return_reward` | `1.0` | reward | Individual bonus for returning own dropped flag |
| `rewards.tag_reward` | `0.5` | reward | Bonus for tagging an opponent |
| `rewards.carrier_tag_bonus` | `1.0` | reward | Extra bonus when the tagged opponent was carrying a flag |
| `rewards.collision_penalty` | `-0.02` | reward | Per macro-step penalty if any substep hit a wall |
| `rewards.progress_weight` | `0.0` | weight | Optional potential-based shaping weight (`0.0` = off) |

### 2.4 Viewer & Camera (`configs/render.yaml`)
Controls the optional interactive `pygame` window (ignored during headless training):

| Parameter | Baseline Value | Units | Purpose |
| :--- | :--- | :--- | :--- |
| `screen.width_px × height_px` | `1280 × 760` | px | Display canvas size |
| `screen.fps` | `60` | FPS | Target refresh rate for smooth visual inspection |
| `camera.pixels_per_meter` | `20.0` | px/m | World-to-screen scale factor |
| `camera.default_zoom` | `0.75` (`[0.2, 4.0]`) | scale | Initial camera magnification and clamping bounds |

### 2.5 PPO Training & Experiments (`configs/train.yaml`, `configs/experiments/*.yaml`)
Controls rollout dimensions (`num_envs: 512`, `num_steps: 128`), optimization (`lr: 3e-4`, `anneal_lr: true`, `gamma: 0.99`, `gae_lambda: 0.95`, `clip_eps: 0.2`), model architecture (`mlp` or `gru`, `hidden: 256`), and logging cadence (`updates_per_chunk: 50`). Named experiment presets in `configs/experiments/` (such as `f2_1v0_mlp`, `f2_1v0_curriculum`, `f2_1v0_gru`) layer focused overrides cleanly over the base configs.

---

## 3. Declarative 2D Arena Representation

Rather than maintaining separate collision math for rectangles, polygons, and borders, every 2D arena is compiled into a **single geometric primitive: a list of 2D line segments**.

An arena definition contains five logical blocks:
1. **Dimensions (`width_m`, `height_m`):** Defines the playable rectangular bounds in meters (e.g., `24.0 × 16.0 m`). The loader automatically generates the **4 outer boundary segments** enclosing `[0, width_m] × [0, height_m]`.
2. **Symmetry Mode (`symmetry`):** Enforces fair Red vs. Blue geometry during validation (`src/configs/arena.py`):
   - `rotate_180` (default): 180° rotational symmetry around the arena center.
   - `mirror_x`: Left–right mirror symmetry across the vertical centerline.
   - `4-way` (`rotate_180` + `mirror_x`): Symmetric under both transformations.
3. **Internal Walls & Boxes:**
   - *Free segments* (`[[x1, y1], [x2, y2]]`) represent angled walls, dividers, or corridors.
   - *Axis-aligned boxes* (`[x, y, w, h]`) are automatically decomposed into **4 line segments** (top, right, bottom, left).
4. **Spawn Points (`spawns.red`, `spawns.blue`):** Lists of `(x, y, heading_deg)` poses for each team (`<= max_team_size`).
5. **Bases & Flags (`bases`, `flags`):** Circular home bases `(x, y, radius_m)` and flag stands `(x, y, radius_m)` for `red` and `blue`.

```mermaid
flowchart LR
    YAML["Arena Layout File"] --> B["4 Outer Boundary Segments"]
    YAML --> S["Free Internal Line Segments"]
    YAML --> X["Rectangular Boxes (4 Segments Each)"]
    B --> UNI["Unified Segment List"]
    S --> UNI
    X --> UNI
    YAML --> META["Spawns & Circular Objective Zones"]
```

> [!IMPORTANT]
> **GPU Batching & Runtime Augmentation:** Vectorized GPU engines cannot loop over variable-length lists per environment. `compile_arena` pads every arena's segment array to `max_segments = 64` with a boolean `segment_mask` so raycasting and collisions remain branchless. During curriculum training, `CTFEnv(..., random_flip_y=True)` also applies a pure-JAX vertical mirror (`flip_arena_y`) on `50%` of random resets to double effective map diversity without duplicating YAML files.

### Map Creation & Validation Tooling
- `scripts/map_editor.py`: Interactive symmetric map editor (`M` cycles `rotate_180` / `mirror_x` / `4-way`, `Y` flips vertically, `Shift+S` saves a copy).
- `scripts/generate_maps.py`: Procedural labyrinth generator for Stage 4 dead-end training maps.
- `scripts/render_maps.py`: Headless PNG preview generator and `compile_arena` validator across `configs/maps/`.

---

## 4. Reference Schemas (YAML)

### 4.1 Modular Config Layout (`configs/*.yaml`)
```yaml
# configs/agent.yaml
body: { radius_m: 0.5, linear_speed_mps: 9.0, angular_speed_dps: 200.0 }
perception: { ray_count: 90, fov_deg: 120.0, max_range_m: 10.0 }
tagger: { enabled: true, range_m: 8.0, cooldown_s: 0.8, hits_to_tag: 1, carrier_can_fire: true }

# configs/simulation.yaml
physics: { tick_hz: 60.0, collision_iterations: 2, max_segments: 64, max_team_size: 5 }

# configs/environment.yaml
episode: { max_steps: 1800, action_repeat: 6, team_size: 2, score_limit: 3, opponents: active }
rules: { requires_own_flag_at_home: true, flag_auto_return_s: 15.0, respawn_s: 2.5 }
rewards:
  capture_reward: 10.0
  win_reward: 20.0
  pickup_reward: 1.0
  return_reward: 1.0
  tag_reward: 0.5
  carrier_tag_bonus: 1.0
  collision_penalty: -0.02
  progress_weight: 0.0
```

### 4.2 Symmetric CTF Arena Map Layout (`configs/maps/*.yaml`)
```yaml
name: "s101_center_box"
dimensions: { width_m: 24.0, height_m: 16.0 }
symmetry: rotate_180             # rotate_180 | mirror_x | 4-way
spawns:
  red:  [[2.5, 8.0, 0.0], [2.5, 6.0, 0.0]]
  blue: [[21.5, 8.0, 180.0], [21.5, 10.0, 180.0]]
bases:
  red:  { pos: [2.0, 8.0], radius_m: 1.5 }
  blue: { pos: [22.0, 8.0], radius_m: 1.5 }
flags:
  red:  { pos: [2.0, 8.0], radius_m: 0.5 }
  blue: { pos: [22.0, 8.0], radius_m: 0.5 }
walls:
  boxes:
    - [10.0, 6.0, 4.0, 4.0]      # [x, y, width_m, height_m]
  segments: []                   # [[[x1, y1], [x2, y2]], ...]
```

---

**Navigation:** [Index](../README.md) | **Next:** [02. Simulation & Perception](02_simulation_and_perception.md)
