# DECO-SWARM v2 — Method Evaluation and Recommended Roadmap

> Scope: Comparative evaluation of `documents/01–06` (teammate's proposed architecture and roadmap) against the project requirements document (PDF, RS), open points, and recommended progression method.
> Date: 2026-11-27

---

## 1. Short Answer

- **Overall direction is solid.** Pure JAX, headless simulation, fixed-size arrays + masks, ego-centric observation, GRU + MAPPO + CTDE, 3-stage curriculum, and pool-based self-play align well with the literature and hardware constraints. No need to change the foundation.
- **The main issue is ordering.** The roadmap is waterfall-style: finish the entire simulation first, then the viewer, then the agent, then the curriculum. In RL, environment design bugs (missing observations, reward hacking, unplayable rules) **only surface once you train**. Instead of finishing the full simulation upfront, I recommend building a **thin, end-to-end working vertical slice** and actually training something at every stage (Section 4).
- **The docs are largely a translation of the v1 (single-agent navigation) system.** Rewards, observation layout, curriculum thresholds, and the 5-rule checkpoint system were designed for navigation. Several critical parts need updating for CTF (Section 3).
- **The "export to another engine for better visuals" goal** affects design right from the start: units, sensor contract, and policy export must be locked down early. The cheapest and most reliable path is to **record matches played in JAX and replay them in another engine (Godot/Unity/Blender)**, avoiding live inference entirely (Section 5).

---

## 2. Strengths of the Proposed Method (Keep These)

| Topic | Why it is right |
| :--- | :--- |
| Headless simulation ↔ read-only viewer separation | Preserves training speed. The same separation also makes future export to another engine easy. |
| Functional `reset/step` API, immutable `EnvState` PyTree | Matches JAX's `jit`/`vmap`/`scan` model directly (same as RS IR-API-01). |
| `MAX_SEGMENTS` padding + `segment_mask` | The right solution for variable-length maps on GPU. |
| No global coordinates, ego-centric observation | Prevents map memorization. Partial observability is itself part of the research. |
| 60 Hz physics / 10 Hz decisions, raycast only at macro-step end | Prevents tunneling and cuts raycast cost by 6×. |
| `terminated` vs `truncated` distinction, GRU pre-step hidden state and `(1-done)` masking notes | The two most common bugs in Recurrent PPO. Having them written down upfront is valuable. |
| Full-buffer advantage normalization, gradient clipping, entropy | Standard and sound PPO settings. |
| Mann–Whitney U, 5 seeds, zeroed/shuffled channel ablations | Solid experimental design taking the Lowe et al. (2019) warning seriously. |

---

## 3. Issues, Inconsistencies, and Gaps

### 3.1 Observation design is insufficient for CTF (critical)

- **Semantic classes are not separated.** The 7 values per ray `[dist, is_wall, is_ally, is_enemy, is_objective, cos, sin]` in Doc 02 merge flag and base into a single "objective" class. Meanwhile RS specifies `C = {wall, ally, enemy, flag, base, none}`. In CTF, without distinguishing **own flag / enemy flag** and **own base / enemy base**, the agent cannot tell what it is heading toward.
  Recommendation: `{none, wall, ally, enemy, own_flag, enemy_flag, own_base, enemy_base}` one-hot + "is hit agent carrying flag" bit. Also update RS IR-DATA-02 (`K(1+|C|)`) accordingly.
- **`rel_cos`, `rel_sin` are constant.** These values are always identical for a given ray index. Putting them in the observation inflates the rollout buffer by ~28% while carrying zero information. On an 8 GB GPU this matters: 512 envs × 6 agents × 128 steps × 640 floats ≈ 1 GB. Add them as a fixed positional encoding inside the network instead.
- **Only one ego-polar bearing exists.** CTF needs at least two references: **bearing to own base** (explicitly required by RS FR-SEN-03) and **bearing to enemy flag stand**. Since the stand position is fixed map knowledge, it is not cheating. Dropped flag position should NOT be given—communication should carry that, which is the interesting part of the research.
- **State vector has 2 values.** Needed: am I carrying a flag, is our own flag stolen, tag/respawn timer, am I in my own half.

### 3.2 How the communication channel is learned is unspecified (critical)

RS states "message head is part of πθ, shaped by the same reward as movement." This has two very different interpretations:

1. **Message = stochastic action (RIAL style):** Message is sampled and reinforced with PPO. Easy to implement, but credit assignment is very hard. In the literature it usually learns slowly or not at all.
2. **Message = differentiable output (DIAL/CommNet/TarMAC style):** Gradients flow from the receiver's loss into the sender's network. **This is my recommendation.**

Practical equivalent in JAX for the differentiable approach:
- In the PPO update, a chunk (32 steps) is unrolled via `lax.scan` **with all agents on the team together**. The carry holds all agents' GRU states and their last messages. Messages are not read from the buffer; they are recomputed with current parameters. Actions and log-probs come from the buffer.
- Therefore **minibatches must be split by environment (env), not by agent**. Agents on the same team must stay in the same minibatch. The "shuffle chunks" step in Doc 04 should be adjusted accordingly.
- The message at the start of a chunk is taken from the buffer with `stop_gradient` (truncated BPTT).
- This decision must be made before Phase 3 because it dictates buffer structure and the update loop.

### 3.3 Game rules are underspecified

- **Tag rule is ambiguous** ("proximity/LOS tagging"). In classic CTF, you can only tag an opponent **on your own half**. Without this rule, gameplay degenerates: everyone camps the flag stand.
  Recommendation: auto-tag (no separate action head), i.e., contact with an opponent on your own half makes them drop the flag and gives an N-second respawn penalty. Keeps the action space small.
- **Dropped flag:** what happens to it? Does it stay where dropped, return to stand, or return when touched by a teammate? Needs a decision.
- **Episode end:** RS says "ends on first capture" (FR-SIM-05). Simple and good—keep it. However, 300 steps (30 s) may be too short for a round-trip and skirmish on a 1000 px map; test 400–600 steps.

### 3.4 Rewards and curriculum are carryovers from navigation

- Rewards in Docs 01/03 (progress to goal, exploration grid, time-scaled goal bonus, `97.5%` promotion threshold) were tuned for navigation. For CTF:
  - Team reward must be zero-sum: capture `+1`, loss `-1`, draw `0`.
  - Shaping rewards (approaching flag, pickup, tagging carrier) **must be annealed toward zero over training**. Otherwise in self-play, agents learn to farm shaping rewards instead of winning.
  - Promotion thresholds should be set per stage. E.g., 90% navigation success for Stage 1 (RS WP2 criterion), 80% win rate vs. bots for Stage 2 (RS WP3 criterion).
- **"Success rate" is undefined in self-play.** Because the opponent constantly changes, win rate does not measure progress. Measure progress **against a fixed evaluation suite**: heuristic bots + frozen past checkpoints + Elo.

### 3.5 5-rule checkpoint system is overly complex

- Rollback + LR halving hurts reproducibility (RS NFR-REP-01) and makes the trigger condition (success rate) meaningless in self-play.
- Recommendation: periodic full-state saves (weights, optimizer, step, RNG, config, git commit; RS IR-DATA-04), `latest`/`final` checkpoints, and periodic snapshots for the self-play pool are enough. Only add rollback if you actually observe collapse.

### 3.6 Performance target is aimed at the wrong place

- **10,000 SPS is a very low bar for JAX.** Simple 2D environments easily reach 10⁶+ SPS on a single GPU. Raycast cost: 1024 envs × 6 agents × 90 rays × ~50 primitives ≈ 2.8×10⁷ intersections/step—trivial for a GPU.
- **The bottleneck will be network training, not simulation** (CNN + GRU + chunked BPTT). The metric to measure should be "end-to-end training SPS."
- **Compute budget must be calculated.** RS conditions: comm on/off × FOV 120°/180° × 2v2/3v3 × 5 seeds = **40 training runs**. Plus there are two laptops. The solution is **parallelizing seeds via `vmap`** (PureJaxRL technique): 5 seeds run simultaneously in one process on one GPU.

### 3.7 Reproducibility detail

- Some JAX GPU operations (scatter-add, etc.) are non-deterministic. For FR-SIM-07, `XLA_FLAGS=--xla_gpu_deterministic_ops=true` should be used and covered by a test.

### 3.8 Don't reinvent the wheel

- **JaxMARL** (already cited as [15] in RS) includes `ippo_rnn` / `mappo_rnn` implementations: recurrent MAPPO, GAE, and done-masking are ready out of the box. **Referencing and adapting** this instead of writing the PPO loop from scratch saves weeks and lowers bug risk. Designing the environment interface to match JaxMARL's `MultiAgentEnv` is also beneficial.
- Libraries: `flax`, `optax`, `orbax-checkpoint`, `distrax` (for distributions).

### 3.9 JAX-specific requirements for self-play and bots

- **Heuristic bots must also be `jit`-compatible pure functions.** They may use global (privileged) state. Writing them in Python would destroy throughput.
- **Opponent pool** should be stored on GPU as a fixed-size, stacked parameter PyTree (e.g., K=8 slots). Each env selects an opponent by index, and the opponent network runs via `vmap` over those parameters.

### 3.10 Risk on H1 (+20% win-rate gain)

- For communication to make a real difference, **the environment must require communication**. That calls for narrow FOV (120°), line-of-sight blocking walls, attacks coming from directions the defender cannot see, and dropped flag locations known only to the agent that saw them.
- This hypothesis must be tested **at the earliest possible stage**: against bots, before self-play (Section 4, Step 4). If communication makes no difference against bots, maps and FOV can be adjusted early.

---

## 4. "Should the Simulation Be Completely Finished First?" — Recommendation: No

### What to lock down vs. what can evolve

| Lock down upfront (contract) | Can evolve along the way |
| :--- | :--- |
| `reset/step` API signature and shapes | Physics details (friction, acceleration) |
| Observation and action schema (ray count, classes, units) | Map variety, procedural generation |
| Unit system (meters/seconds) | Reward weights |
| Core CTF rules (pickup, capture, tag, termination) | Viewer visual polish |

### Recommended ordering (something is **trained** at the end of every step)

| Step | Contents | Definition of done | Est. duration |
| :--- | :--- | :--- | :--- |
| **0. Contract** | Repo skeleton, config classes, `SIM_CONTRACT.md` (units, obs/action schema, rules) | Contract doc + tests for stub API | 1 week |
| **1. Minimal sim + viewer** | Open arena + a few boxes, 1v1/2v2, movement + sliding collision, semantic raycast, flag pickup/capture (no tag). Simple pygame viewer + human mode | Unit tests, playable in viewer, SPS benchmark | 2 weeks |
| **2. First learning** | JaxMARL-based IPPO, MLP then GRU. Task: 1v0, pick up enemy flag and bring to base | ≥90% success (RS WP2 criterion) | 2 weeks |
| **3. Full CTF + bots** | Tag, half-court rule, respawn, dropped flag. Heuristic attacker/defender bots in JAX. CTDE MAPPO, no comm | Team starts beating bots | 3 weeks |
| **4. Comm + early H1 test** | Differentiable message head, attention/mean pooling, env-level minibatch. Comm on vs. off against bots | Meaningful gap with comm on. Otherwise tune map/FOV | 3 weeks |
| **5. Self-play** | Opponent pool (70% latest, 30% past), Elo, fixed eval suite, shaping anneal | Elo rises monotonically, no collapse | 3–4 weeks |
| **6. Experiments & analysis** | 5 seeds × all conditions (with `vmap`), ablations (zeroed/shuffled), 3v3→5v5, message logging, PCA/t-SNE/K-means/silhouette | RS WP4 criteria | 4–6 weeks |
| **7. Visual export** | Match recording → replay in another engine (Section 5) | Demo video | can run in parallel |

This ordering aligns with the WP1–WP4 schedule in RS, just integrating pieces earlier. Advantages:
- Issues like missing observation info, reward hacking, or rule bugs are caught in **weeks 2–3**, not month 4.
- The biggest scientific risk—"does communication actually help"—is tested **before** self-play.
- Every step yields a working demo, which is great for progress reports and advisor meetings.

---

## 5. Strategy for Exporting to Another Environment (Visualization)

### Option A — Record + replay (recommended)
- JAX simulation plays the match. Per frame, agent position, orientation, flag state, tag events, and messages are saved as `.npz`/JSON. RS IR-DATA-03 already requires this log, so little extra work.
- Godot/Unity/Blender replays this log **purely visually**. 3D models, animations, and lighting are completely unconstrained.
- **Zero simulation mismatch risk**, because physics only ever runs in JAX.

### Option B — Live inference in target engine
- Weights are exported to ONNX or plain NumPy and the policy runs inside the engine.
- Sensors and physics must be replicated **identically**: ray count/FOV/range, class encoding, speed limits, 10 Hz decision frequency, action semantics. Even a small discrepancy can break the policy (sim-to-sim gap).
- Makes sense if interactivity is needed (e.g., human playing against agents). Unnecessary effort if the goal is just nice visuals.

### Things to do upfront for either option
- **Use meters instead of pixels.** E.g., agent radius 0.5 m, map 50×50 m. Game engines operate in metric units; `px` units invite conversion bugs on export. Convert to screen pixels only in the viewer's camera.
- Version the obs/action schema in `SIM_CONTRACT.md`. Bump the version number on any change.
- Store config and contract version in checkpoints.

---

## 6. Minor Suggestions for Architecture

- **Network sizes are reasonable.** 1D-CNN → 128, ego MLP → 32, GRU 128. Start with message size `d` = 8–16. Small `d` also makes clustering analysis (H2) easier.
- Rays are not circular (180° arc), so circular padding is not needed in the CNN. If 360° FOV is tried later, use `wrap` padding.
- **CTDE critic input:** "Agent-specific global state" from the MAPPO paper (global state + agent's own features) is a good starting point. Since the critic is not used during the 5v5 generalization test, it does not strictly have to be team-size invariant.
- **"Channel closed" baseline:** Same architecture, message input always zeroed, and the communication head receives no gradients during training. Keeps parameter count identical for a fair comparison.
- **Actions:** Movement (5) + rotation (3) multi-discrete is enough. Since tagging is automatic, no extra head is needed.

---

## 7. Open Questions to Decide

1. Message learning: differentiable (recommended) or stochastic action?
2. Tag rule: auto-tag on contact in own half (recommended) or separate action?
3. Dropped flag: stay on ground or return to stand?
4. Visualization export: replay (recommended) or live inference? Which target engine?
5. PPO backbone: JaxMARL adaptation (recommended) or from scratch?
6. Units: confirm switch to meters (recommended)?

---

## 8. Summary

Your teammate's architecture is a solid foundation. What I recommend changing is not the foundation, but the **ordering** and **CTF-specific details**:

1. Vertical slices with training at every step instead of waterfall.
2. Adapt observations to CTF: separate classes, add two reference bearings, expand self state, drop constant cos/sin.
3. Make communication differentiable and use env-level minibatches accordingly.
4. Clarify tag/half-court rules, structure rewards as zero-sum + annealed shaping.
5. Simplify the checkpoint system, measure progress against a fixed evaluation suite.
6. Accept that training is the bottleneck: `vmap` seeds, reference JaxMARL.
7. Use metric units + record/replay for visual export.
