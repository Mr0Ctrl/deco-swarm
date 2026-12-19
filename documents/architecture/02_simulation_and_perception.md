# 02. Headless 2D Simulation & Ego-Centric Perception

**Navigation:** [Index](../README.md) | **Previous:** [01. Configuration & Arenas](01_configuration_and_arenas.md) | **Next:** [03. Environment, Rewards & Curriculum](03_environment_rewards_and_curriculum.md)

---

## 1. The Headless Principle & Two-Timescale Execution

The pure-JAX simulation core (`src/sim/`) has **zero graphical dependencies**. It advances positions, resolves collisions, processes laser tags/flag states, and computes sensor readings purely on the accelerator. Keeping simulation decoupled from `pygame` ensures training never pays window, font, or drawing overhead.

A critical design choice is running physics and policy decisions on **two different timescales**:
1. **Physics & Collision at 60 Hz ($\Delta t = 1/60\text{ s}$):** Fast-moving agents taking large steps can "tunnel" straight through thin wall segments in a single frame. Stepping kinematics and collisions at 60 Hz keeps per-tick displacement (`0.15 m` at `9.0 m/s`) much smaller than the agent's `0.5 m` radius, making tunneling impossible.
2. **Policy Decisions & Raycasting at 10 Hz (`action_repeat = 6`):** Evaluating a neural network and casting 90 rays every 16 ms is both unnecessary for tactical steering and computationally wasteful. Holding each decision for `6` physics substeps (`jax.lax.scan`) means perception only needs to be computed once at the end of the 6-tick macro-step—cutting raycast workload by **6×** with no loss in control fidelity.

> [!TIP]
> Always compute raycast perceptions **after** the final physics substep of a decision cycle rather than on every 60 Hz tick. Only kinematics, collisions, laser tagging, and flag checks belong inside the inner 6-step loop.

---

## 2. Continuous 2D Kinematics

Agents operate in a continuous 2D metric world frame (origin at bottom-left, `+x` right, `+y` up), where `0°` points along `+x` and `90°` points along `+y` (counter-clockwise), with heading $\theta \in [0^\circ, 360^\circ)$. (The viewer flips `y` only when drawing on screen.) Each decision supplies forward/backward thrust ($u_{\text{fwd}} \in \{-1, 0, +1\}$), lateral strafe ($u_{\text{strafe}} \in \{-1, 0, +1\}$), and rotation rate ($u_{\text{rot}} \in \{-1, 0, +1\}$).

1. **Rotation:** Heading updates linearly by $\theta \leftarrow (\theta + u_{\text{rot}} \cdot \omega_{\max} \cdot \Delta t) \bmod 360^\circ$.
2. **Quake-Style Strafe Normalization:** If an agent simultaneously presses forward and strafe, the combined vector $(u_{\text{fwd}}, u_{\text{strafe}})$ would have magnitude $\sqrt{2} \approx 1.414$, granting a 41% diagonal speed exploit. Whenever $\|(u_{\text{fwd}}, u_{\text{strafe}})\|_2 > 1$, the command vector is normalized to unit length before scaling by `linear_speed_mps`.
3. **Body-to-World Projection:** Using the unit forward vector $\hat{f} = (\cos\theta, \sin\theta)$ and perpendicular left vector $\hat{l} = (-\sin\theta, \cos\theta)$, the world velocity is $(u_{\text{fwd}}\hat{f} + u_{\text{strafe}}\hat{l}) \cdot v_{\max}$, and position advances by $\mathbf{v} \cdot \Delta t$.

---

## 3. Smooth Sliding Collisions

Rather than halting an agent dead when it touches a wall—which traps policies in corners—the engine uses **circle-to-segment sliding collision resolution**:

1. Given an agent circle at center $\mathbf{c}$ with radius $R$, and a wall segment from $\mathbf{p}_1$ to $\mathbf{p}_2$ with direction $\mathbf{d} = \mathbf{p}_2 - \mathbf{p}_1$:
   $$t = \text{clamp}\!\left(\frac{(\mathbf{c} - \mathbf{p}_1) \cdot \mathbf{d}}{\|\mathbf{d}\|_2^2},\; 0,\; 1\right), \qquad \mathbf{q} = \mathbf{p}_1 + t\mathbf{d}$$
   Here $\mathbf{q}$ is the closest point on the finite wall segment to the agent's center.
2. If the distance $\|\mathbf{c} - \mathbf{q}\|_2 < R$, the agent is penetrating the wall. It is pushed outward along the surface normal $\hat{n} = (\mathbf{c} - \mathbf{q}) / \|\mathbf{c} - \mathbf{q}\|_2$ just enough to sit flush at distance $R$, and a collision flag is recorded. *(Edge guards: skip masked/degenerate segments where $\|\mathbf{d}\|_2^2 = 0$, and fall back to $\hat{n} = (1, 0)$ if $\|\mathbf{c} - \mathbf{q}\|_2 \le 10^{-6}$ so division by zero never occurs.)*
3. Because pushing out along only the normal preserves tangential motion, the agent **glides smoothly along walls**. Running **2 relaxation passes** per physics tick ensures that pushing out of one wall at an acute corner does not leave the agent embedded in the adjacent wall.

Base and flag checks use **circle-circle overlap** ($\|\mathbf{c}_{\text{agent}} - \mathbf{c}_{\text{zone}}\|_2 \le R_{\text{agent}} + R_{\text{zone}}$). Alive agents also resolve **circle-to-circle agent collisions** symmetrically by pushing overlapping agents apart by half the penetration depth each. Tagged agents become invisible to collisions and rays until respawn.

---

## 4. Ego-Centric Partial Observability (POMDP) — `SIM_CONTRACT v2`

Agents **never receive global `(x, y)` map coordinates**. Global coordinates invite policies to memorize specific map layouts and break completely when spawning on randomized arenas or vertically flipped maps. Instead, every observation is expressed strictly in the **agent's own body frame** as a flat `909`-float vector (`float32`, all values in `[-1, 1]`):

### 4.1 3-Group Panoramic Semantic Raycasts (`90 × 10 = 900` floats)
Evenly spaced rays sweep across $[\theta - \text{FOV}/2,\; \theta + \text{FOV}/2]$ (`90` rays over `120°`, ordered from right `-fov/2` to left `+fov/2`). Each ray solves a **2D parametric ray-segment intersection** against every active wall segment (`segment_mask`) and ray-circle intersection against alive agents, bases, and flags:

$$\det = r_x s_y - r_y s_x, \qquad t = \frac{(p_{1,x} - o_x)s_y - (p_{1,y} - o_y)s_x}{\det}, \qquad u = \frac{(p_{1,x} - o_x)r_y - (p_{1,y} - o_y)r_x}{\det}$$

If $|\det| \ge 10^{-8}$ and $0 \le t \le 1$, $0 \le u \le 1$, the ray hits at normalized distance $t$.

Because ray index already encodes the ray's angle, v2 omits redundant angle features and reports **three non-occluding semantic groups** (`10` floats per ray):
- **Solid Group (`4`):** `[solid_d / max_range_m, wall, ally, enemy]` — stops at the nearest wall or alive agent (`1.0, 0, 0, 0` if nothing hit; agent never sees its own body).
- **Flag Group (`3`):** `[flag_d / max_range_m, own_flag, opp_flag]` — nearest flag closer than `solid_d` (`1.0, 0, 0` if none). Carried flags ride on their carrier and remain visible to everyone except the carrier itself.
- **Base Group (`3`):** `[base_d / max_range_m, own_base, opp_base]` — nearest base pad closer than `solid_d` (`0.0` on every ray when standing inside, `1.0, 0, 0` if none).

### 4.2 Self & HUD State (`9` floats)
Matching DeepMind FTW's strict POMDP rules, agents receive **zero global GPS coordinates, base compasses, or time-left counters**:
- **Previous Action (`4`):** `[prev_fwd, prev_left, prev_turn]` in `{-1, 0, 1}` + `prev_fire` in `{0, 1}` (zeroed on reset) — lets the recurrent core detect wall stalls and firing actions.
- **HUD & Match Status (`5`):** `[carrying_flag, own_flag_home, enemy_flag_home, in_own_base, tag_cooldown / cooldown_s]`.

### 4.3 Full v2 Observation Summary (`909` floats)

| Tensor | Shape | Count | Content |
| :--- | :--- | :---: | :--- |
| **Panoramic Rays** | `(90, 10)` | `900` | Solid (`4`: `dist, wall, ally, enemy`), Flag (`3`: `dist, own, opp`), Base (`3`: `dist, own, opp`) |
| **Self & HUD** | `(9,)` | `9` | `prev_action(4)` + `carrying_flag`, `own_flag_home`, `enemy_flag_home`, `in_own_base`, `tag_cooldown_norm` |

---

## 5. Multi-Discrete Action Mapping (`MultiDiscrete([3, 3, 3, 2])`)

The policy outputs four independent categorical branches (`3 + 3 + 3 + 2 = 11` logits, `54` joint combinations):
- **Move (`3`):** `0: None (0)`, `1: Forward (+1)`, `2: Backward (-1)`
- **Strafe (`3`):** `0: None (0)`, `1: Strafe Left (+1)`, `2: Strafe Right (-1)`
- **Turn (`3`):** `0: None (0)`, `1: Turn Left CCW (+1)`, `2: Turn Right CW (-1)`
- **Fire (`2`):** `0: No-Op`, `1: Fire` (instant forward laser ray up to `tagger.range_m` when `tagger.enabled` and cooldown is ready; teammates do not block it)

Decoupling forward/back, strafe, rotation, and firing lets an agent strafe, aim, and fire simultaneously with only `11` logits. *(In Phase 3 MARL, an inter-agent communication head will run alongside these motor branches.)*

---

**Navigation:** [Index](../README.md) | **Previous:** [01. Configuration & Arenas](01_configuration_and_arenas.md) | **Next:** [03. Environment, Rewards & Curriculum](03_environment_rewards_and_curriculum.md)
