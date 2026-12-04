# SIM_CONTRACT v2

Version: `v2`. Any change to the observation or action layout bumps the version.
Checkpoints store this version.
- v0 → v1: rays split into solid / flag / base groups (bases no longer hide agents); previous action added to the observation (916 → 1010).
- v1 → v2 (integration of `main` + `mozkaya_new`, see `new/entegrasyon_kararlari_tr.md`): 10 Hz decisions, 180 s matches with a score limit, time limit → `truncated`; rays drop the carrier bit (10 values); circles are seen from inside at distance 0; a carried flag is visible on its carrier; target bearings and time left removed; self state is main's 9 values (1010 → 909); laser, respawn and flag drop added (laser off by default).

## Units and coordinates
- Meters, seconds, degrees. Pixels exist only in the viewer (`render.camera.pixels_per_meter`).
- Origin at bottom-left corner, +x right, +y up.
- Heading: degrees, counter-clockwise from +x, kept in [0, 360).
- The viewer flips y when drawing (screen y grows downward).

## Timing
- Physics: `simulation.physics.tick_hz` = 60 Hz.
- Decisions: every `environment.episode.action_repeat` = 6 ticks → 10 Hz.
- Episode: `environment.episode.max_steps` = 1800 decisions = 180 s, or until a team reaches `score_limit` = 3.

## Agents
- Order: `["red_0", ..., "red_{n-1}", "blue_0", ..., "blue_{n-1}"]`, n = `team_size`.
- Arrays with an agent axis use this order. Team index: red = 0, blue = 1.
- `reset(key)` picks each team's spawn points at random from the map's spawn list.

## Action space (per agent, multi-discrete, 3 × 3 × 3 × 2 = 54)
| Index | Name    | Values                                |
| :---- | :------ | :------------------------------------ |
| 0     | move    | 0 = none, 1 = forward, 2 = back       |
| 1     | strafe  | 0 = none, 1 = left, 2 = right         |
| 2     | turn    | 0 = none, 1 = left (CCW), 2 = right   |
| 3     | fire    | 0 = no, 1 = yes                       |

- Movement speed is `agent.body.linear_speed_mps`. Forward + strafe is normalized so the diagonal is not faster.
- `fire` is a no-op while `agent.tagger.enabled` is false (default, for opponent-free tasks), so the layout does not change.

## Laser, respawn, flags
- One hit tags (`hits_to_tag: 1`, no shield). The beam hits the nearest alive enemy along the heading, within `tagger.range_m` (12.5 m) and in front of the nearest wall. Teammates do not block it. Firing (hit or miss) starts `tagger.cooldown_s` (0.8 s).
- A flag carrier can fire (`carrier_can_fire`). No field restriction.
- A tagged agent drops a carried flag where it stands (the flag becomes stray), stops moving and is invisible to rays and collisions, and respawns after `rules.respawn_s` (2.5 s) at its fixed spawn (agent i of a team → that team's spawn i). No spawn protection.
- Stray flag: the owner team touching it returns it to its stand; the enemy touching it picks it up; after `rules.flag_auto_return_s` it returns by itself.
- Capture: a carrier inside its own base while its own flag is at its stand (`requires_own_flag_at_home`).

## Observation (per agent, egocentric, flat float32 vector)
1. Rays: `R = agent.perception.ray_count` rays spread over `fov_deg`, centered on the heading, ordered from right (−fov/2) to left (+fov/2). The ray order encodes the angle; there are no angle features.
   Each ray reports three groups (F = 10 values per ray):
   - **Solid** (blocks the ray): `[solid_d / max_range_m, wall, ally, enemy]`.
   - **Flag** (seen only if nothing solid is in front; does not block): `[flag_d / max_range_m, own_flag, opp_flag]`.
   - **Base** (same rule as flags): `[base_d / max_range_m, own_base, opp_base]`.
   - No hit in a group: distance = 1.0 and all class bits 0.
   - An agent never sees its own body. A circle the agent stands in (base, flag) is seen at distance 0 on every ray.
   - A carried flag rides on its carrier and is visible to everyone except the carrier itself.
2. Self state (S = 9):
   `[prev_fwd, prev_left, prev_turn]` in {−1, 0, 1}, `prev_fire` in {0, 1} (zero after reset),
   `carrying_flag`, `own_flag_home`, `enemy_flag_home`, `in_own_base` (center within base radius + body radius),
   `tag_cooldown / cooldown_s`.

Size: `R * F + S` = 90 * 10 + 9 = **909**. All values are in [−1, 1].

## Step output
`obs, state, reward, terminated, truncated, info = env.step(key, state, actions)`
- `reward`: per agent, from `environment.rewards`:
  capture (zero-sum: scoring team +, other team −), pickup, return, tag, carrier-tag bonus,
  collision penalty (per step touching a wall), and at episode end win + / loss − / draw 0.
- `terminated`: a team reached `score_limit`.
- `truncated`: the time limit (`max_steps`) was reached without that.
- Either one auto-resets the env inside the same `step`: the returned `obs` and `state` already belong to the new match.
- `info`: values from before the auto-reset: `score` (2,) and `events` (per-agent bools, OR-ed over the ticks of the step):
  `picked_up`, `returned`, `captured`, `collided`, `tagged_enemy`, `tagged_carrier`, `got_tagged`.

### Note for training (Phase 2)
Time left is not in the observation, so a time-limit cut should bootstrap from the value of the last state instead of treating it as a true end. Because of the auto-reset, the last observation of the old match is not returned. Options: treat truncation as done (simple, slightly biased), or add the pre-reset observation to `info` (costs a second raycast per step). To be decided in Phase 2.
