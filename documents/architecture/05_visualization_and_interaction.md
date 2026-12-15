# 05. Decoupled Visualization, Camera & Interactive Modes

**Navigation:** [Index](../README.md) | **Previous:** [04. Agent Architecture & Training](04_agent_architecture_and_training.md) | **Next:** [06. v2 Development Roadmap](06_development_roadmap.md)

---

## 1. Strict One-Way Observation Boundary

The 2D viewer (`src/rendering/`, launched via `scripts/play.py`) is a **strictly read-only observer** of simulation state. It never steps physics, never modifies agent positions, and is never imported by `scripts/train.py`.

During visual inspection, `CTFEnv.step` advances normally on JAX and exposes a lightweight snapshot of world geometry, agent poses, raycast hits, laser beams, and flag/base states to host NumPy arrays once per rendered frame. Because the boundary is strictly one-way, headless training runs at full GPU speed with zero `pygame` overhead.

---

## 2. Virtual 2D Camera

A virtual camera converts metric world coordinates $(w_x, w_y)$ (origin bottom-left, `+y` up) onto screen pixel coordinates $(s_x, s_y)$ (`+y` down) inside a `1280 × 760` display window using `pixels_per_meter = 20.0`:

$$\text{screen}_x = (w_x - c_x) \cdot (p_{\text{ppm}} \cdot z) + \frac{W}{2}, \qquad \text{screen}_y = (c_y - w_y) \cdot (p_{\text{ppm}} \cdot z) + \frac{H}{2}$$

where $(c_x, c_y)$ is the camera center in world meters and $z$ is the zoom factor (default `0.75`, clamped to `[0.2, 4.0]`).

The camera supports three intuitive controls:
- **Mouse-Wheel Zoom:** Multiplies zoom by `1.1×` or `0.9×`.
- **Right-Click Drag Panning:** Shifts $(c_x, c_y)$ inversely by screen drag delta divided by scale, so panning feels 1:1 at every zoom level.
- **Smooth Agent Following (`C`):** Tracks the currently watched agent (`TAB` cycles between agents).

---

## 3. Layered Rendering Order & Visual Conventions

To keep overlapping elements readable—especially when debugging raycast occlusion and team movement—every frame is drawn in a fixed **5-layer order** on a dark slate background using an alpha-blended overlay surface:

1. **Base & Flag Zones:** Team-tinted circular bases and flags (home stand vs. stray vs. carried on carrier).
2. **Arena Walls & Obstacles:** Solid light-gray line segments for outer boundaries, internal walls, and decomposed boxes.
3. **Panoramic Sensor Rays (`F1`):** Semi-transparent sensor beams on the alpha overlay with semantic hit dots at detected wall, agent, flag, and base intersections (plus laser beam flashes when firing).
4. **Agents & Indicators:** Team-colored agent circles (Red vs. Blue, dimmed/respawn timer when tagged), forward heading vectors, and flag-carrier markers.
5. **HUD Telemetry:** Alpha overlay composited onto the main canvas, topped by monospace status lines (live FPS, zoom level, active mode, map name, watched agent, episode return, score, and shortcut hints).

---

## 4. Interactive Modes & Controls (`scripts/play.py`)

`scripts/play.py` supports three modes on the exact same physics and camera pipeline:

- **Human Control (`--mode human`):** Maps keyboard inputs directly to motor/laser commands. Ideal for verifying new maps, checking corridor clearances, and testing wall sliding.
- **Random Baseline (`--mode random`):** Steps all agents with uniform random actions to sanity-check spawns and collisions.
- **Trained Policy Playback (`--policy <run_dir>`):** Loads a trained `mlp` or `gru` checkpoint and runs inference at **10 Hz** (querying the network once every `6` physics ticks and holding that action across the `60 Hz` render frames). Supports:
  - `--greedy` for deterministic `argmax` playback instead of stochastic sampling.
  - `--live-agent` to override the run's frozen `config.yaml` with your current `configs/agent.yaml` (e.g., testing speed/FOV changes on an existing policy).
  - `--exp <name>` / `--map <map_path>` / `--team-size <n>` / `--laser` for quick scenario overrides.
  - **`H` (Human Takeover):** Seamlessly take manual keyboard control of the watched agent mid-match during policy playback.

| Input | Action |
| :--- | :--- |
| `W` / `S` | Move Forward / Backward (Human mode or Takeover) |
| `A` / `D` | Strafe Left / Right (Human mode or Takeover) |
| `Q` / `E` or `Left` / `Right` | Rotate Heading Left / Right (Human mode or Takeover) |
| `SPACE` | Fire laser tagger (when `--laser` / `tagger.enabled`) |
| `H` | Toggle Human Takeover during `--policy` playback |
| `TAB` | Cycle watched agent (`red_0`, `blue_0`, ...) |
| `F1` | Toggle raycast beam & hit-dot overlay |
| `F2` | Reset arena & zero recurrent `GRU` hidden state |
| `C` | Toggle smooth camera follow on/off |
| `Right-Click + Drag` / `Wheel` | Pan camera / Zoom in and out |
| `ESC` | Exit viewer |

> [!IMPORTANT]
> **Resetting Recurrent Memory on Replay:** Whenever a match ends (`terminated | truncated`) or the user triggers a manual reset (`F2`), the policy playback loop **zeros out the `GRU` hidden state** (`carry`). Carrying stale hidden state across a reset causes the agent to hallucinate walls from the previous run.

---

**Navigation:** [Index](../README.md) | **Previous:** [04. Agent Architecture & Training](04_agent_architecture_and_training.md) | **Next:** [06. v2 Development Roadmap](06_development_roadmap.md)
