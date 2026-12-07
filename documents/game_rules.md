# DECO-SWARM Game Rules

> Rules for the 2D Capture the Flag game. The rules are based on DeepMind's FTW CTF game (Jaderberg et al. 2018). Values not specified in the paper were chosen by us and are marked "our choice" below.
> Numbers reflect the default values under `configs/`. Changing the config changes the game; this document is written against the code on the `integration` branch.
> Technical definition of observations and actions (vector layout, dimensions): [`SIM_CONTRACT.md`](SIM_CONTRACT.md). Rationale behind decisions: [`new/integration_decisions.md`](new/integration_decisions.md).

---

## 1. Objective

Two teams, Red and Blue, try to take the opposing team's flag and bring it back to their own base. Bringing the enemy flag to your own base scores **1 point** (a capture). The first team to reach **3 captures** wins. If 180 seconds elapse and neither team has reached 3, the team with more captures wins; if tied, the match ends in a draw.

## 2. Arena

| | Value |
| :--- | :--- |
| Size | 60 m × 40 m. Origin at bottom-left corner, `x` right, `y` up |
| Bases | Circle, radius 2.5 m. Red `(6, 20)`, Blue `(54, 20)` |
| Flags | Circle, radius 0.9 m. Initially rests on the stand at the center of its own base |
| Walls | Outer boundary + inner walls depending on the map |
| Symmetry | Maps have 180° rotational symmetry. Checked on load; asymmetric maps are rejected |

Maps (`configs/maps/`):
- `ctf_open`: no inner walls.
- `ctf_pillars`: 4 boxes of 5 × 7 m and an 8 m vertical wall in the center.

## 3. Teams and Agents

- Default is **2v2** (`environment.episode.team_size`). Since maps have 5 spawn points per team, up to 5v5 can be played.
- Agent ordering: `red_0, red_1, ..., blue_0, blue_1, ...`
- Each agent is a circle: radius **0.5 m**, max speed **9 m/s**, turn rate **200°/s**.
- At match start, each team's agents are placed **randomly** among their team's spawn points.

## 4. Time

- Physics runs at **60 ticks** per second.
- Agents make decisions every **6 ticks**, i.e., **10 decisions** per second. The chosen action is applied for 6 ticks.
- A match lasts **1800 decisions** = **180 seconds**, or ends early when a team reaches 3 captures.

## 5. Actions

At each decision step, each agent chooses four components (3 × 3 × 3 × 2 = 54 combinations):

| Choice | Options |
| :--- | :--- |
| Forward/back | none, forward, backward |
| Strafe | none, left, right |
| Turn | none, left (counter-clockwise), right |
| Fire | no, yes |

- Forward/back and strafe can be performed simultaneously. Diagonal movement speed is normalized, so moving diagonally is not faster.
- When the laser is disabled (default), **fire** does nothing.

## 6. Movement and Collision

- An agent hitting a wall does not stop; it **slides** along the wall and cannot penetrate it.
- If two agents overlap, both are pushed back equally. When agent-agent and agent-wall overlaps occur together, walls take priority.
- If an agent touches a wall during a decision step, this is recorded as `collided` and incurs a small penalty (see §11).

## 7. Flag Rules

**Touch:** An agent is considered touching a flag if its center is within **1.4 m** (agent radius + flag radius) of the flag's center. Only alive agents can touch flags.

| Situation | What happens |
| :--- | :--- |
| Touching enemy flag (at stand or on ground) | The agent **picks up** the flag and begins carrying it. If multiple candidates touch on the same tick, the closest one gets it. An agent already carrying a flag cannot pick up a second one. |
| Carrying a flag | The flag moves with the carrier. |
| Touching own flag while on the ground | The flag immediately **returns** to its stand. If an enemy also touches it on the same tick, return wins. |
| Touching own flag while at its stand | Nothing happens. |
| Flag stays on the ground for **15 seconds** | Automatically returns to its stand (our choice). |

**Capture:** A capture occurs when an agent carrying the enemy flag moves its center **inside its own base**, provided **its own flag is at its stand**. If your own flag is stolen or on the ground, you cannot score; you must return your own flag first. On capture, the scoring team gets +1 and the carried flag returns to the enemy's stand.

## 8. Laser, Tagging, and Respawn

> The laser is currently **disabled** (`agent.tagger.enabled: false`). The initial training task has no opponents (1v0), so it is not needed. To enable it, set `true` in config or pass `--laser` to the viewer.

- The laser fires a straight beam in the direction the agent is facing. Range is **12.5 m** (our choice).
- The beam hits the **closest alive enemy** in front of it. **Walls** block the beam; teammates do not.
- **One hit** is enough; there are no shields.
- Every shot, hit or miss, triggers a **0.8-second** cooldown (our choice). The agent cannot fire again until the cooldown expires.
- A flag carrier can also fire. There are no no-fire zones on the field.
- Two agents can tag each other on the same tick; both are taken out of play.

**Tagged agent:**
1. If carrying a flag, **drops** the flag at its current location. The flag remains on the ground and the rules in §7 apply.
2. Is out of play for **2.5 seconds** (our choice): cannot move, fire, touch flags, appear in rays, or participate in collisions.
3. When the timer expires, respawns at **its own fixed spawn point**: the `i`-th agent on a team always returns to its team's `i`-th spawn point.
4. No spawn protection after respawning.

## 9. Order Within a Tick

On every physics tick, events happen in this order:
1. Laser cooldowns and respawn timers tick down; agents whose timers expire respawn (if laser is enabled).
2. Agents move.
3. Collisions are resolved.
4. Firing agents shoot; tagged agents drop flags and leave play (if laser is enabled).
5. Flag rules execute: carried flag follows carrier → return → pickup → 15 s rule → capture.

One decision step repeats this loop 6 times. Any event (pickup, capture, tag, ...) occurring on any of those 6 ticks counts for that decision step.

## 10. Perception (What Does an Agent See?)

Agents do not know the map or their own coordinates; they perceive the world solely through rays.

- **90 rays** spread across a **180°** field of view from right to left around the agent's facing direction, each with max range **25 m**.
- Each ray reports three layers:
  - **Solid object** (stops the ray): wall, teammate, or enemy, plus distance.
  - **Flag** (does not stop the ray): own flag or enemy flag, plus distance. Occluded if a solid object is in front.
  - **Base** (does not stop the ray): own base or enemy base, plus distance. Occluded if a solid object is in front.
- An agent does not see its own body. A circle it is standing inside (base, flag) is seen on every ray at **distance 0**.
- A carried flag is visible on top of its carrier. Only the carrier itself cannot see it.
- Tagged (out-of-play) agents are invisible.

Additionally, each agent knows: its previous action, whether it is carrying a flag, whether its own flag and the enemy flag are at their stands, whether it is in its own base, and its laser cooldown. It does **not** know remaining time or target bearings.

## 11. Rewards (for Training)

At each decision step, each agent receives a reward (`configs/environment.yaml` → `rewards`):

| Event | Who | Reward |
| :--- | :--- | :--- |
| Capture | **All** agents on scoring team / all agents on opposing team | **+10 / −10** (zero-sum) |
| Picking up enemy flag | Picking-up agent | +1 |
| Returning own flag | Touching agent | +1 |
| Tagging an enemy | Tagging agent | +0.5 |
| Tagging an enemy flag carrier | Tagging agent | +1 (in addition to tag reward) |
| Touching a wall | Touching agent | −0.02 (per decision step) |
| Match end | Winning team / losing team / draw | **+20 / −20 / 0** |

- There is no separate penalty for being tagged. Lost time and dropping the flag are already the cost.
- When the laser is disabled, tag rewards are always 0.

## 12. Match End

| How it ended | Signal |
| :--- | :--- |
| A team reached 3 captures | `terminated = True` |
| 180 s elapsed, neither team reached 3 | `truncated = True` |

In both cases, the environment **automatically resets to a new match** on the same step. The finished match's score and events remain in `info`.
