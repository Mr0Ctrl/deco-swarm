# Map Design & Curriculum Guide

> **Scope:** Guidelines for designing Capture the Flag (CTF) arenas in `configs/maps/`, ordering them into a progressive curriculum, and preventing policy overfitting / map memorization.
> **Engine Contract:** Follows [`SIM_CONTRACT.md`](SIM_CONTRACT.md), [`configs/agent.yaml`](../configs/agent.yaml), and [`configs/simulation.yaml`](../configs/simulation.yaml).

---

## 1. Hard Map Design Rules (Engine Constraints)

All maps are validated by [`compile_arena`](../src/configs/arena.py). Every map YAML must obey:

1. **Team Symmetry (`rotate_180`, `mirror_x`, or `4-way`):**
   Every map YAML declares `symmetry: rotate_180` (default), `mirror_x`, or `4-way`.
   - **`rotate_180`:** Every point `(x, y)` has a twin at `(W - x, H - y)` with heading `(h + 180) % 360`; box `[x, y, w, h]` has twin `[W - x - w, H - y - h, w, h]`.
   - **`mirror_x`:** Left–right mirror across `x = W / 2` (`(W - x, y)`, heading `(180 - h) % 360`).
   - **`4-way`:** Satisfies both `rotate_180` and `mirror_x`.
   - *(Runtime Augmentation)* During curriculum training, `CTFEnv(..., random_flip_y=True)` also applies a pure-JAX vertical mirror (`flip_arena_y`) on 50% of random resets.
2. **Minimum Passage Width (`>= 2.5 m`):**
   Agents have `radius_m: 0.5` (`1.0 m` diameter).
   - **Tight choke / gate:** `2.5 – 3.0 m`
   - **Standard corridor / 2-agent passing:** `3.5 – 5.0 m`
3. **Dead-End Geometry:**
   Agents have a forward ray fan (`120°` FOV in `configs/agent.yaml`, no rear rays) and turn at `200°/s`.
   - Keep dead-end **width `>= 3.5 m`** so an agent can turn around cleanly without scraping walls.
   - Keep dead-end **depth `5 – 10 m`** (within `max_range_m: 10.0`) so the agent sees the back wall and uses GRU memory to avoid re-entering checked alcoves.
   - Never place bases, flags, or spawns inside narrow traps (`< 2.5 m` clearance).
4. **Segment Budget (`max_segments: 64`):**
   - Outer arena border = `4` segments.
   - Each `box` = `4` segments; each `segment` = `1` segment.
   - Prefer `walls.segments` (thin walls) in dense labyrinths to stay within `64` segments. (Raise `physics.max_segments` in `configs/simulation.yaml` only if denser maps require it.)

---

## 2. Criteria for Sorting Curriculum Stages

Order maps along **5 measurable difficulty axes**:

| Axis | Easy | Hard | Capability Tested |
| :--- | :--- | :--- | :--- |
| **1. Line of Sight (LOS)** | Flag/base visible from spawn | Fully occluded (`>25 m` or blocked) | Exploration vs. greedy homing |
| **2. Path Tortuosity** (`L_shortest / L_direct`) | `1.0 – 1.1` | `1.5 – 2.5+` | Multi-waypoint pathing |
| **3. Route Branching** | `1` open area | `2–4` lanes / junctions | Route choice & flanking |
| **4. Dead-End Depth** | `0` dead ends | Multiple `5–10 m` cul-de-sacs | **GRU memory** (avoiding loops) |
| **5. Dynamics** | Static walls | Moving gates | Timing & state tracking |

---

## 3. Curriculum Map Ladder

Target **5 maps per stage** (**4 training + 1 held-out evaluation**) for Stages 1–5, keeping `ctf_open.yaml` and `ctf_pillars.yaml` intact at `configs/maps/`:

```text
configs/maps/
├── ctf_open.yaml            # Stage 0 baseline (open field)
├── ctf_pillars.yaml         # Stage 2 baseline (pillars)
├── stage1_single/           # 5 maps (4 train + 1 eval): 1 central obstacle
├── stage2_multi/            # 5 maps (4 train + 1 eval): multiple scattered objects
├── stage3_corridors/        # 5 maps (4 train + 1 eval): connected labyrinths, no dead ends
├── stage4_deadends/         # 5 maps (4 train + 1 eval): labyrinths with symmetric dead ends
└── stage5_gates/            # (Planned) 5 maps: corridors + moving walls/gates
```

### Stage Descriptions
- **Stage 0 — Open Field:** No obstacles. Verifies locomotion, flag pickup, and return.
- **Stage 1 — Single Obstacle:** One central obstacle (box, diamond/angled wall, or divider) blocking the direct line between bases. Forces left/right avoidance.
- **Stage 2 — Multiple Scattered Objects:** `3–6` symmetric pillars/walls creating `2–3` lanes and partial occlusion.
- **Stage 3 — Basic Labyrinth (No Dead Ends):** Connected corridors and loops (every corridor leads somewhere). High occlusion and tortuosity without traps.
- **Stage 4 — Labyrinth with Dead Ends:** Adds symmetric `3.5–5.0 m` wide cul-de-sacs off main corridors to test GRU memory and backtracking.
- **Stage 5 — Complex / Dynamic Arena:** Combines corridors, dead ends, and periodic moving gates.

---

## 4. Training Progression, Agent Count & Anti-Overfitting

### Curriculum Execution
- **Agent / Combat Progression:**
  1. `1v0` (laser OFF): Run Stages `0 -> 4` to validate navigation, GRU memory, and zero map overfitting.
  2. `2v0` -> `2v2` vs. Bots (laser ON): Train on Stages `2 -> 5` with combat, respawn, and moving gates.
  3. `2v2` Self-Play + Communication: Full multi-agent training across mixed Stage `2–5` maps.
- **Stage Advancement & Replay Mixing:**
  - Advance from Stage `k` to `k+1` when capture rate reaches **`>= 85–90%`** on Stage `k` (including its **held-out eval map**).
  - During Stage `k` training, sample **`70–80%`** Stage `k` maps and **`20–30%`** Stage `0..k-1` maps to prevent catastrophic forgetting.

### Agents Online
- **Per episode:** `1` agent (`1v0`) for initial navigation curriculum; `4` agents (`2v2`, default `team_size: 2`) for full CTF (`max_team_size: 5` supported).
- **Parallel GPU envs:** `512 – 2048` parallel `CTFEnv` instances.

### Preventing Map Memorization (Randomization)
Agents receive **egocentric lidar rays + local self-state (`909` floats)** with no global `(x, y)` coordinates, but can still overfit to a single layout or fixed spawn angle. Prevent this via:
1. **Geometric diversity across the 5 maps per stage:** Vary arena dimensions (`50x35`, `60x40`, `70x45`), base placement (centerline vs. diagonal corners), and wall shapes.
2. **Spawn & heading randomization:** Include `5+` spawns per team with varied `(x, y)` and varied `heading_deg` (`0°`, `±45°`, `±90°`, `180°`) sampled on `reset()`.
3. **Held-out eval map per stage:** Never train on `*_eval.yaml`; a large train-vs-eval gap signals memorization.
4. **Moving-gate phase randomization (Stage 5):** Randomize initial gate cycle phase on `reset()`.
5. **Optional lidar noise:** Small Gaussian noise (e.g. `±0.05 m`) on ray distances prevents latching onto exact wall distances.

---

## 5. Quick Visual Review

Render PNG previews of all maps (walls, bases, flags, spawns, headings, and segment counts) with:

```bash
venv/bin/python scripts/render_maps.py
```
