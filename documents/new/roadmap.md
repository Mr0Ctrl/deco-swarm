# DECO-SWARM v2 — Roadmap

> **Principle:** Instead of finishing the entire simulation before moving to training, maintain a **working and trainable** version at every phase. Rules and constants live in `configs/*.json`. `null` fields mark points not yet decided.
> **Learning:** Each phase has a "concepts to understand" list. As we write the code together, we internalize these topics as well.

## Decisions Made

| Topic | Decision |
| :--- | :--- |
| Language / framework | Pure JAX. Reference and adapt JaxMARL for PPO/MAPPO. |
| Units | Meters / seconds / degrees |
| Communication | Differentiable messages (DIAL/CommNet style), 1-step delay, intra-team |
| Tag | Laser tagging (separate `fire` action, cooldown) |
| Dropped flag | Flag returns to stand when carrier is tagged |
| Visuals | Record → replay in another engine for high-quality visuals. Also live play for human vs. bot (Phase 5). |
| Config format | JSON (RS IR-DATA-01 says "YAML", needs updating) |

---

## Phase 0 — Foundation and Learning (≈1–2 weeks)

**Goal:** Learn the tools, set up the skeleton.
- Repo layout: `src/{sim,envs,models,training,rendering,eval}`, `tests/`, `configs/`
- JSON loader: convert to frozen dataclasses, raise on required fields left `null`.
- Read JaxMARL's `mappo_rnn` code line by line and run it on a small environment.

**Gate:** Config tests pass. JaxMARL example trains on our GPU.
**Concepts to understand:** `jit`, `vmap`, `lax.scan`, PyTree, PRNG key management; PPO and GAE logic.

---

## Phase 1 — Minimal CTF Simulation + Viewer (≈2–3 weeks)

**Goal:** A fast, human-playable 2D CTF.
- `EnvState`, kinematics, sliding wall collision, agent-agent push-apart
- Semantic raycast (classes from `observation.json`)
- Flag pickup, return to base, capture → episode end. **No laser yet.**
- pygame viewer: human mode, ray visualization
- JaxMARL `MultiAgentEnv` interface

**Gate:** Collision/raycast/rule unit tests pass, playable in viewer, SPS measured across thousands of envs with `vmap`, same seed produces identical results.
**Concepts to understand:** Fixed shapes + masks, branchless code with `jnp.where`, auto-reset.

---

## Phase 2 — First Learning (≈2 weeks)

**Goal:** See the training pipeline work end-to-end.
- IPPO, first MLP, then 1D-CNN + GRU
- Task: 1v0, pick up enemy flag and bring it to base
- Initial shaping weights (`rewards.json`)
- Checkpointing (weights, optimizer, step, RNG, config, git commit), TensorBoard

**Gate:** ≥90% success on 1v0 task (RS WP2 criterion). AI watch mode works in viewer.
**Concepts to understand:** Storing hidden states and `done` masking in Recurrent PPO, `terminated` vs `truncated`.

---

## Phase 3 — Full Game + Rule-Based Bots (≈3 weeks)

**Goal:** Real CTF, without communication.
- Laser, respawn, half-court rule. `null` fields in `game_rules.json` are decided here.
- Heuristic bots as pure functions in JAX (attacker + defender)
- MAPPO + CTDE critic, against 2v2 bots

**Gate:** Our team consistently beats the bots.
**Concepts to understand:** CTDE, centralized critic input, multi-agent credit assignment.

---

## Phase 4 — Communication + Early H1 Check (≈3 weeks) ⚠️ Most critical phase

**Goal:** See early whether communication helps.
- Message head + mean pooling. Team unrolled together across the chunk. Minibatches split by env.
- Channel modes: open / closed / zeroed / shuffled
- Communication vs. no-communication comparison against bots

**Gate:** Meaningful win-rate gap when communication is enabled. **If not:** narrow FOV, add line-of-sight blocking walls, enlarge the map, then retry.
**Concepts to understand:** DIAL/CommNet/TarMAC differences, gradient flow through messages.

---

## Phase 5 — Self-Play + Human vs. Bot (≈3–4 weeks)

**Goal:** Strategies that go beyond the bots.
- Opponent pool (70% latest, 30% past), stacked parameters on GPU
- Fixed evaluation suite (bots + frozen checkpoints) and Elo
- Annealing shaping rewards to zero
- **Human vs. bot:** a human controls one agent via keyboard in the viewer, others run policy. Since simulation remains in JAX, there is zero sim-to-sim gap.

**Gate:** Elo rises steadily, policy does not collapse. Playable match with a human player.
**Concepts to understand:** Non-stationarity, cyclic forgetting, Elo.

---

## Phase 6 — Experiments and Analysis (≈4–6 weeks)

**Goal:** Test the hypotheses in the RS (H1, H2).
- 5 seeds, parallel via `vmap`. Conditions: communication × FOV (120/180) × team size (2v2/3v3)
- Ablations (zeroed/shuffled), 3v3 → 5v5 generalization
- Message logging (with game-state labels), PCA/t-SNE, K-means, silhouette
- Mann–Whitney U, bootstrap confidence intervals

**Gate:** RS WP4 criteria.

---

## Phase 7 — Visual Export and Demo (can run in parallel from Phase 5)

- Match recording format (`.npz`/JSON: per-frame pose, orientation, flag, laser events, messages)
- Replay in target engine (Godot / Unity / Blender, **not yet decided**)
- **Optional:** If humans should play in the polished engine, the engine acts only as the render and input layer. Simulation stays in JAX and state is streamed live over a socket, keeping sim-to-sim gap at zero.

---

## Open Points (`null`s in configs)

- Laser: can you only tag on your own half, can a carrier fire, range/cooldown, one-hit tag
- Can you score while your own flag is stolen
- Respawn protection
- Episode length, speeds, sensor range (tuned by playing in the viewer)
- Shaping weights and anneal duration
- Do rays see bases / stop at bases, are tagged agents visible
- Is the flag stand at the base or elsewhere on the field
- Choice of visual engine
