# 03. Environment Loop, Reward Shaping & Curriculum Learning

**Navigation:** [Index](../README.md) | **Previous:** [02. Simulation & Perception](02_simulation_and_perception.md) | **Next:** [04. Agent Architecture & Training](04_agent_architecture_and_training.md)

---

## 1. The Episodic Macro-Step Loop (`src/envs/ctf_env.py`)

`CTFEnv` wraps the 60 Hz physics engine into pure-JAX `reset(key)` and `step(key, state, actions)` transitions at **10 Hz**:

1. **Reset:** Samples an arena from `map_probs` (unless a fixed `map_id` is passed), optionally applies a 50/50 vertical mirror (`random_flip_y=True` when `map_id is None`), places Red and Blue agents at randomized team spawns, resets flag stands, scores, and cooldowns, and returns `(obs, state)`.
2. **Macro-Step (`action_repeat = 6`):**
   - Decodes each agent's `(move, strafe, turn, fire)` discrete action into world commands.
   - Advances the 60 Hz physics simulation for up to `6` substeps inside `jax.lax.scan`.
   - **Latches events** across all substeps (OR-ing `picked_up`, `returned`, `captured`, `collided`, `tagged_enemy`, `tagged_carrier`, `got_tagged`).
   - **Checks termination/truncation:** `terminated` triggers if a team reaches `score_limit` (default `3`, or `1` in `1v0` nav); `truncated` triggers at `max_steps` (`1800` for `2v2`, `600`–`900` for `1v0`).
   - Computes per-agent rewards, auto-resets finished matches inline, and returns `(obs, state, reward, terminated, truncated, info)`.

---

## 2. Termination vs. Truncation

Distinguishing *why* an episode ended is essential for unbiased value estimation:
- **Terminated (`terminated = True`):** The episode ended naturally because a team reached `score_limit`. There is no future return after this state, so Generalized Advantage Estimation (GAE) masks future bootstrapped value to **`0`**.
- **Truncated (`truncated = True`):** The episode simply hit `max_steps` (the clock ran out). The world did not physically end; ideally the critic's estimate $V(s_{t+1})$ is bootstrapped for TD targets (while resetting the GRU hidden state for the new episode).

> [!IMPORTANT]
> Confusing `terminated` with `truncated`—or masking out bootstrap values on timeouts—teaches the critic that approaching a flag near the end of the episode suddenly has zero value, distorting policies near the time horizon. *(Note: because `CTFEnv.step` auto-resets inline, `last_obs` after truncation already belongs to the new match unless pre-reset obs is stored in `info`; Phase 2 PPO uses `done = terminated | truncated` for both reset masking and GAE simplicity, with `SIM_CONTRACT.md` noting pre-reset bootstrapping as a future refinement.)*

---

## 3. Capture the Flag Rules & Reward Shaping

### 3.1 DeepMind FTW 2D Rules (`configs/environment.yaml`)
- **Flag Pickup & Scoring:** Touching the enemy flag picks it up. Carrying it back to your own base scores **1 point**, **only while your own team's flag is safely at its stand** (`requires_own_flag_at_home: true`).
- **1-Hit Laser Tagging & Respawn:** When `tagger.enabled` is true, firing projects an instant forward beam (`range_m = 8.0`, `cooldown_s = 0.8`). Hit opponents drop any carried flag on the spot (stray) and respawn at their fixed team spawn after `respawn_s = 2.5 s`. Teammates do not block laser beams, and flag carriers can fire (`carrier_can_fire: true`).
- **Flag Returns:** A teammate touching a stray own flag **instantly returns** it to base; untouched stray flags auto-return after `flag_auto_return_s = 15.0 s`.
- **1v0 Navigation Mode (`opponents: none`):** Used in Phase 2 single-agent navigation curricula (`team_size: 1`, `score_limit: 1`). Blue agents remain dead/inactive so Red learns pure obstacle navigation, flag pickup, and return-to-base before multi-agent combat begins.

### 3.2 Reward Structure
DECO-SWARM v2 combines **zero-sum team outcomes** with **lightweight individual event shaping** (`configs/environment.yaml`):

$$R_t = r_{\text{capture}} + r_{\text{win/loss}} + r_{\text{pickup}} + r_{\text{return}} + r_{\text{tag}} + r_{\text{collision}} + r_{\text{progress}}$$

| Component | Default Value | Scope | Purpose |
| :--- | :---: | :--- | :--- |
| `capture_reward` | `±10.0` | Team (zero-sum) | `+10` to scoring team, `-10` to conceding team |
| `win_reward` | `±20.0` | Team (zero-sum) | At match end: winner `+20`, loser `-20`, draw `0` |
| `pickup_reward` | `+1.0` | Individual | Picking up the enemy flag |
| `return_reward` | `+1.0` | Individual | Returning own stray flag to base |
| `tag_reward` | `+0.5` | Individual | Tagging an opponent with the laser |
| `carrier_tag_bonus` | `+1.0` | Individual | Extra bonus if the tagged opponent carried a flag |
| `collision_penalty` | `-0.02` | Individual | Per macro-step penalty if any substep hit a wall |
| `progress_weight` | `0.0` | Individual | Optional potential-based shaping $w \cdot (d_{t-1} - d_t)$ (`0` = off) |

> [!TIP]
> **Why `time_penalty` is avoided and `progress_weight` uses potential differences:** Applying a constant per-step negative penalty causes untrained agents to accumulate huge negative returns before ever reaching a flag, destabilizing early value estimates. Similarly, potential-based progress $w \cdot (d_{t-1} - d_t)$ telescopes over trajectories ($\sum (d_{t-1} - d_t) = d_0 - d_T$), preventing agents from farming reward by oscillating back and forth.

### Episode Telemetry Contract
Every step exposes structured diagnostics in `info` before auto-reset: `score` `(2,)` and per-agent `events` (`picked_up`, `returned`, `captured`, `collided`, `tagged_enemy`, `tagged_carrier`, `got_tagged`).

---

## 4. Progressive Curriculum & Domain Randomization

Training directly on complex multi-room mazes from scratch wastes millions of steps. DECO-SWARM organizes `1v0` navigation into a **5-stage progressive curriculum** (`configs/curricula/nav_1v0.yaml`, `src/training/curriculum.py`):

| Stage | Name | Training Maps | Held-Out Eval Map | Core Skill |
| :---: | :--- | :--- | :--- | :--- |
| **0** | `open` | `ctf_open` | — | Thrust, strafing, rotation, pickup & return |
| **1** | `single_obstacle` | `s101`–`s104` (4 maps) | `s105_eval_diamond` | Wall sliding around single boxes/angled barriers |
| **2** | `multi_obstacle` | `s201`–`s204`, `ctf_pillars` (5 maps) | `s205_eval_scatter` | Multi-obstacle routing & sightline recovery |
| **3** | `corridors` | `s301`–`s304` (4 maps) | `s305_eval_narow_lanes` | Border-attached lanes & fortress loops |
| **4** | `dead_ends` | `s401`–`s404` (+ generated mazes) | `s405_eval_labyrinth` | Cul-de-sacs & backtracking via `GRU` memory |

### Anti-Overfitting & Advancement Rules
- **Map Mixing & Replay (`replay: 0.25`):** While on Stage $k > 0$, `75%` of resets sample Stage $k$ maps and `25%` replay earlier stages `0..k-1` to prevent catastrophic forgetting.
- **Runtime Vertical Mirror (`random_flip_y=True`):** Random resets apply `flip_arena_y` with `50%` probability, doubling effective layout variety without duplicating map files (forced `map_id` eval/viewer runs stay unflipped).
- **Held-Out Evaluation Gate (`advance_at: 0.9`):** After at least `min_episodes: 500` on Stage $k$, the trainer evaluates `eval_envs: 64` parallel episodes on Stage $k$'s held-out `_eval_` map. Advancing to Stage $k+1$ requires **both** training success and eval success $\ge 90\%$ (with a `max_chunks_per_stage: 3` safety cap so runs never stall forever on a single stage).

In **Phase 3–4 MARL**, this curriculum extends to **2v2 team play**: Stage 1 (`1v0` nav) $\rightarrow$ Stage 2 (`2v2` vs. scripted heuristic bots with laser tagging) $\rightarrow$ Stage 3 (communication-enabled self-play against a historical opponent pool).

---

## 5. Parallel Batched Environments & Auto-Reset

To feed PPO with uncorrelated on-policy experience, `num_envs` (`512`) independent arenas step synchronously via `jax.vmap`. Whenever an arena finishes (`terminated | truncated`), `CTFEnv.step` **auto-resets inline** on the same step:
- The returned `next_obs[i]` is already the **initial observation of the new episode**, so the next policy forward pass runs immediately with zero host-device stalls.
- Terminal metadata (`score`, `events`) is captured in `info[i]` before resetting so curriculum tracking and logging remain exact.

---

**Navigation:** [Index](../README.md) | **Previous:** [02. Simulation & Perception](02_simulation_and_perception.md) | **Next:** [04. Agent Architecture & Training](04_agent_architecture_and_training.md)
