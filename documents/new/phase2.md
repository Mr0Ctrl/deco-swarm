# Phase 2: First Learning (Detailed Plan)

> Parent plan: [`roadmap.md`](roadmap.md) → Phase 2. Previous phase: [`phase1.md`](phase1.md). Interface: [`../SIM_CONTRACT.md`](../SIM_CONTRACT.md).
> **Goal:** See the training pipeline work end-to-end: env → rollout → GAE → PPO → checkpoint → watch in viewer.
> **Task:** **1v0**. A single Red agent, no opponents. Pick up the Blue flag and bring it to its own base.
> **Duration:** ≈2 weeks. Sub-phases proceed in order, each as a separate commit.

> **Post-integration current state (`main` + `mozkaya_new`, see [`integration_decisions.md`](integration_decisions.md)):**
> - Interface is now **`SIM_CONTRACT` v2**: observation **909** (90 × 10 rays + 9 self-state), no target bearings or remaining time. This replaced v1 (1010) from 2.0.
> - Decision rate **10 Hz** (`action_repeat: 6`), match **180 s** (`max_steps: 1800`) or `score_limit: 3`.
> - Timeout is now **`truncated`** (score limit is `terminated`). See `SIM_CONTRACT` → "Note for training" for GAE bootstrapping.
> - Code paths are `src.*` (e.g., `src/models/`, `src/training/`, `src/configs/loader.py`). `config/` in this doc = `src/configs/`.
> - Laser, respawn, and flag drop are ready, with `agent.tagger.enabled: false` (stays off for 1v0).
> - Rewards also include tag, carrier-tag, and wall collision penalty terms. Set `collision_penalty: 0.0` if wall penalty is unwanted.
> - The rest of this plan (2.1–2.8) is unchanged.
> - **Step-by-step execution order:** [`phase2_steps.md`](phase2_steps.md).

---

## Core Rules for This Phase

1. **Simplest model first.** Build end-to-end training with an MLP first. Add GRU only after the MLP learns 1v0. If something fails to learn, we want only one place to debug.
2. **Entire training inside a single `jit`.** Rollout (`scan`), GAE (`scan reverse`), and PPO update (`scan`) compile together. Python only runs between update chunks for logging and checkpointing.
3. **Parameter sharing.** All agents share the same network—enabled by team-relative observations (Phase 1 symmetry test).
4. **IPPO.** Each agent learns from its own observation, and the critic also sees only local observations. MAPPO's centralized critic arrives in Phases 3–4.
5. **Every experiment is defined by a config.** No hyperparameters hardcoded in Python. Checkpoints store the full resolved config and git commit.

---

## Overview

| # | Sub-phase | File | Output | Est. duration |
| :--- | :--- | :--- | :--- | :--- |
| 2.0 | Observation v1 | `sim/raycast.py`, `envs/ctf_env.py` | 3-layer rays + `prev_action`, `SIM_CONTRACT` v1 (obs 1010) | 0.5 day |
| 2.1 | Experiment configs | `config/loader.py`, `configs/experiments/` | Experiment overrides on base config, `train.yaml` | 0.5–1 day |
| 2.2 | Env additions | `envs/ctf_env.py`, `envs/wrappers.py` | `opponents: none`, progress shaping, `LogWrapper` | 1 day |
| 2.3 | Network + distribution | `models/mlp.py`, `models/distributions.py` | Multi-discrete actor-critic (MLP) | 1 day |
| 2.4 | PPO training | `training/ppo.py` | `make_train(cfg)` → `train(key)`, tested on toy task | 2–3 days |
| 2.5 | Logging + checkpoints | `training/logging.py`, `training/checkpoint.py`, `scripts/train.py` | TensorBoard, save/load/resume | 1 day |
| 2.6 | First training: 1v0 MLP | `configs/experiments/f2_1v0_mlp.yaml` | `ctf_open` → `ctf_pillars`, success rate | 1–2 days |
| 2.7 | 1D-CNN + GRU | `models/rnn.py`, `training/ppo.py` | Recurrent PPO, ≥90% success on 1v0 | 2–3 days |
| 2.8 | AI watch mode | `scripts/play.py` | Load policy from checkpoint and watch | 0.5 day |

**Dependencies** (decide before adding):
- `tensorboardX` + `tensorboard`: for training curves.
- No extra package needed for checkpoints: `flax.serialization` (msgpack) is enough.
- No `distrax` for distributions: categorical distribution is written by hand with `jax.nn.log_softmax` (a few lines).

---

## 2.0 Observation v1 (before training)

**Goal:** Close a blind spot in Phase 1's observation and move closer to FTW. Changing observations after training starts invalidates all checkpoints, so do it now.

**Issue:** In v0, rays report the first hit circle and bases (2.5 m) stop rays. An agent inside a base is invisible from outside, letting defenders hide from attackers—something agents will learn to exploit. `main`'s 2-layer approach solved this.

**Changes**
1. **Split raycast into 3 groups:**
   - **solid** (wall, teammate, enemy): the only group that stops rays
   - **flag:** visible only if no solid object is in front; does not stop rays
   - **base:** same as flag

   11 values per ray: `[solid_d, wall, ally, enemy, carrier, flag_d, own_flag, enemy_flag, base_d, own_base, enemy_base]`.
2. **Add `prev_action`** to observation: `fwd, left, turn ∈ {−1, 0, 1}`, `fire ∈ {0, 1}`. FTW also feeds previous action to the network. Add `prev_action (N, 4)` to `EnvState`.
3. Observation size: `90·11 + 6 + 10 + 4 = 1010`. `SIM_CONTRACT` becomes **v1**.

**Tests:** Rewrite raycast tests for the new groups. New tests:
- [ ] Enemy inside base is visible from outside, and base is also visible on the same ray.
- [ ] Flag and base behind an agent are occluded.
- [ ] `prev_action` is stored in state and written accurately to the last 4 observation slots.

**Definition of done:** All tests pass (70). Symmetry test still passes unchanged. `SIM_CONTRACT.md` updated to v1.

**Measurement:** SPS dropped from ~0.92M to ~0.63M (4096 envs, due to two extra circle groups). Still faster than `main` and more than enough for training.

---

## 2.1 Experiment configs

**Goal:** Override a few fields per experiment without touching base configs (`configs/*.yaml`), and move training hyperparameters into config.

**Why:** The 1v0 experiment needs different settings: `team_size: 1`, no opponents, shorter episode, `score_limit: 1`. Phases 3–6 will have dozens of experiments. Instead of copying `configs/` each time, we write only the diffs.

**Tasks**
1. `configs/train.yaml`: PPO hyperparameters.
   ```yaml
   ppo:
     num_envs: 1024
     num_steps: 128          # rollout length per update
     total_timesteps: 50_000_000
     update_epochs: 4
     num_minibatches: 4
     lr: 3.0e-4
     anneal_lr: true
     gamma: 0.99
     gae_lambda: 0.95
     clip_eps: 0.2
     ent_coef: 0.01
     vf_coef: 0.5
     max_grad_norm: 0.5
   model:
     kind: mlp               # mlp | cnn_gru
     hidden: 256
   log:
     updates_per_chunk: 50   # log + checkpoint every N updates
   ```
   Note (tested in PyYAML): `50_000_000` parses as `int`, fine. However, `5.0e7` parses as a **string**—scientific notation requires an explicit sign on the exponent (`5.0e+7` or `3.0e-4`). The strict loader catches this anyway ("expected int, got str").
2. `schema.py`: add `TrainConfig` (`ppo`, `model`, `log`) and add `train` to `Configs`.
3. **Override:** `load_all(config_dir, experiment=None)`. `configs/experiments/<name>.yaml` is **deep-merged** onto base YAMLs, then strictly validated. Typos in override files also raise errors.
   ```yaml
   # configs/experiments/f2_1v0_mlp.yaml
   environment:
     episode: {team_size: 1, max_steps: 600, score_limit: 1, opponents: none}
   train:
     model: {kind: mlp}
   ```
4. **Saving resolved config:** Export merged config as a single dict (`to_dict(configs)`) to write into checkpoints and TensorBoard.

**Tests (add to `tests/test_config.py`)**
- [ ] Override changes one field while keeping others at base values.
- [ ] Unknown key in override raises an error.
- [ ] Non-existent experiment name raises a clear error.
- [ ] `to_dict` → YAML → load round-trip yields an identical `Configs` object.

**Definition of done:** Tests pass. `load_all("configs", experiment="f2_1v0_mlp")` works.

---

## 2.2 Env additions

**Goal:** Prepare the env for the 1v0 task and training logs. Observation and action layouts **do not change**; `SIM_CONTRACT` stays v0/v2.

**Tasks**
1. **`episode.opponents: active | none`.** When `none`, Blue agents start `reset` with `alive = False` and never respawn. Thanks to Phase 1's "dead agents don't move, aren't seen, don't collide" rules, no other changes are needed. With `team_size: 1`, `N = 2`: `red_0` plays, `blue_0` stays passive.
2. **Progress shaping (potential-based).** `Φ(s) = −distance(agent, target) / map_diagonal`. Target is enemy flag when not carrying, own base when carrying. Add `progress_weight · (γ·Φ(s′) − Φ(s))` to reward.
   - **Why potential-based:** Ng et al. (1999) proved this shaping preserves the optimal policy. An agent cannot farm points by oscillating back and forth because the sum telescopes to zero.
   - When the target switches (on flag pickup), Φ jumps. Prevent this by evaluating Φ for both `s` and `s′` using the same target.
   - Add `progress_weight` to `rewards` config. Remove or `null` unused `exploration_weight` and `cell_size_m` so the strict loader doesn't silently carry dead fields.
3. **`LogWrapper` (`envs/wrappers.py`).** JaxMARL pattern. Accumulate `episode_return` and `episode_length` over an episode. On episode end, copy them to `returned_episode_*` and add `success` (did episode end with a capture) to `info`. Training logs read from here.

**Tests (`tests/test_env.py` and new `tests/test_wrappers.py`)**
- [ ] With `opponents: none`, Blue agents remain `alive = False` and never appear in Red's rays.
- [ ] Agent walking straight toward flag gets positive progress reward; walking away gets negative.
- [ ] Sum of progress rewards over an episode ≈ `progress_weight · (γ^T·Φ_end − Φ_start)` (telescoping check; easier to test with `γ = 1`).
- [ ] `LogWrapper`: `returned_episode_return` matches on a hand-crafted 3-step episode.
- [ ] `success = True` on capture termination, `False` on timeout.

**Definition of done:** Tests pass. Viewer opens single-agent map with `--exp f2_1v0_mlp`.

---

## 2.3 Network + distribution

**Goal:** A network taking observation (916/909) and producing a 4-head action distribution plus a single value estimate.

**Tasks**
1. **`models/distributions.py`: `MultiCategorical`.** Logits arrive as `(…, 3+3+3+2 = 11)` and split into heads.
   - `sample(key)` → `(…, 4)` int
   - `log_prob(a)` = sum of log-probs across the 4 heads
   - `entropy()` = sum of entropies across the 4 heads
2. **`models/mlp.py`: `ActorCritic` (flax.linen).** Two separate trunks (like JaxMARL): actor `obs → 256 → 256 → 11 logits`, critic `obs → 256 → 256 → 1`. `tanh` activations and orthogonal init. Use `scale = 0.01` on the final actor layer so the initial policy is nearly uniform.
3. Network accepts `(B, obs_size)`, flattening the agent axis externally: `B = env × agent`.

**Tests (`tests/test_models.py`)**
- [ ] Output shapes: logits `(B, 11)`, value `(B,)`.
- [ ] Initial entropy is near maximum: `log 3 · 3 + log 2`.
- [ ] `log_prob(sample())` equals the sum of manually computed per-head log-probs.
- [ ] Sampled actions are within valid ranges per head (`0..2`, `0..1` for `fire`).

**Definition of done:** Tests pass.

---

## 2.4 PPO training (MLP)

**Goal:** `make_train(cfg, env)` → `train(key)`. A pure function executing N updates inside a single `jit`. JaxMARL's `make_train` structure adapted to our env and components.

**Structure**
```
train(key)  [jit]
└── scan(update_step, num_updates_per_chunk)
    ├── rollout: scan(env_step, num_steps)            # vmap(env.step) over num_envs
    │     obs → network → sample action → env.step → Transition
    ├── last_value = critic(last_obs)
    ├── advantages, targets = compute_gae(...)          # 0.8
    └── scan(epoch, update_epochs)
          └── scan(minibatch, num_minibatches)
                ├── ratio = exp(new_logp − old_logp)
                ├── actor loss = −min(ratio·A, clip(ratio)·A) − ent_coef·H
                ├── critic loss = clipped (V − target)²
                └── optax: clip_by_global_norm → adam (lr anneal)
```

**Tasks**
1. `Transition` (NamedTuple): `obs, action, log_prob, value, reward, done`. Shape `(T, B)` where `B = num_envs · N`.
2. `RunnerState`: `train_state, env_state, last_obs, key`. Threaded across chunks in a Python loop so training can resume incrementally (needed for checkpointing in 2.5).
3. **Advantage normalization** inside each minibatch.
4. **Returned metrics** (per update): mean episode return, success rate, episode length, actor/critic loss, entropy, `clip_frac`, `approx_kl`.
5. **Passive agents:** In 1v0, `blue_0` is always dead. Its transitions must be **masked out** of the loss; otherwise the network tries to learn from blank observations. Add `valid = alive` to `Transition`.
6. **Toy task test:** Before running on the real env, verify the trainer on a tiny task with a known solution—e.g., 1D reach-target, observation `[pos, target]`, action left/right. Should learn in seconds. Fastest way to isolate trainer bugs (signs, axes, masks) from CTF complexity.

**Tests (`tests/test_ppo.py`)**
- [ ] `train` runs with small config (`num_envs = 8`, `num_steps = 16`, 2 updates). Metrics are finite (no NaNs).
- [ ] Training twice with the same key gives identical parameters (determinism).
- [ ] On the toy task, mean return increases markedly after training.
- [ ] Masked (`valid = False`) transitions do not affect the loss.

**Definition of done:** Tests pass.

---

## 2.5 Logging + checkpoints

**Goal:** Monitor training, pause and resume from where it left off, and load trained agents later.

**Tasks**
1. **`scripts/train.py --exp f2_1v0_mlp`.** Load config, set up env and trainer. Main loop: `for chunk: runner, metrics = train_chunk(runner)`. Log metrics and save checkpoint after each chunk.
2. **Run directory:** `runs/<date>_<exp>/`, containing `config.yaml` (resolved config), `tb/` (TensorBoard), and `ckpt/`. Add `runs/` to `.gitignore`.
3. **TensorBoard (`tensorboardX`):** `return`, `success_rate`, `ep_len`, losses, `entropy`, `approx_kl`, `clip_frac`, `SPS`. x-axis is env steps.
4. **Checkpoint (`flax.serialization.to_bytes`):** parameters, optimizer state, update count, env step, RNG key, config, and `git rev-parse HEAD`. Also store `SIM_CONTRACT` version (`v2`). Raise an error on version mismatch when loading.
5. **`--resume <run>`:** resume from last checkpoint.

**Tests (`tests/test_checkpoint.py`)**
- [ ] Save → load → parameters are bit-identical.
- [ ] **Resume test:** 4 chunks continuous training gives bit-identical parameters to "2 chunks + save + load + 2 chunks".
- [ ] Loading with a different `SIM_CONTRACT` version raises an error.

**Definition of done:** Tests pass. Curves appear in TensorBoard.

---

## 2.6 First training: 1v0 MLP

**Goal:** Observe first learning in CTF and find initial shaping weights.

**Steps**
1. `ctf_open` (no inner walls), 1v0, `max_steps: 600` (40 s), `score_limit: 1`. Success metric: fraction of episodes ending in capture.
2. Order:
   - Try **sparse reward only** (capture + pickup) first to see if it learns.
   - If not, add `progress_weight`.
   - Save every change as a separate experiment config.
3. Once `ctf_open` reaches ≥90% success, repeat on `ctf_pillars`.
4. Keep a short note per experiment: config, step count, final success rate, duration, observations. Notes in `documents/notes/phase2_experiments.md`.

**If stuck, check (in order)**
- If entropy collapses immediately, increase `ent_coef`.
- If `approx_kl` is too large, `lr` or `clip_eps` is too high.
- If value loss explodes, reward scale may be too large—scale down or normalize rewards.
- If agent spins in place, there may be a heading bug in observation. Watch policy in viewer (can pull 2.8 forward).

**Definition of done:** Success rate with MLP measured and recorded on `ctf_open` and `ctf_pillars`. Target ≥90%, though the gate will be checked with the GRU model.

---

## 2.7 1D-CNN + GRU

**Goal:** A model that processes rays spatially and has memory. In Phases 3–4 (opponents, communication), the agent will need to remember what it saw.

**Model (`models/rnn.py`)**
- Split observation:
  - rays `(90, 10)` → `Conv1D(32, k=5) → Conv1D(32, k=5) → flatten`
  - self-state `(9)` → `Dense(64)` (`SIM_CONTRACT` v2)
- Concatenate → `Dense(256)` → **GRU(256)** → actor and critic heads.
- **`ScannedRNN` pattern (JaxMARL):** GRU runs over the time axis via `nn.scan`, resetting hidden state whenever `done` is True (`jnp.where(reset, h0, h)`).

**Recurrent PPO changes (`training/ppo.py`)**
1. Carry hidden state during rollout. Feed `done` into `Transition`. Reset happens based on `done` at the step where the observation arrives.
2. **Store hidden state at rollout start** (`init_hstate`). During training, each minibatch sequence is re-processed starting from this state.
3. **Minibatches split along the env (actor) axis, NOT the time axis**, preserving temporal order of each sequence. JaxMARL's `permutation(axis=1)` pattern.
4. Select MLP vs. GRU path via `model.kind`. Both paths must pass the same tests.

**Tests (`tests/test_rnn.py`)**
- [ ] Output after a `done = True` step matches a freshly initialized GRU.
- [ ] T steps with `nn.scan` == T single-step calls (identical output).
- [ ] Recurrent `train` runs on small config and is deterministic.

**Definition of done:** **≥90% success** on `ctf_pillars` 1v0 with the GRU model.

---

## 2.8 AI watch mode

**Goal:** Watch the trained agent in the viewer and visually verify it is genuinely playing the game.

**Tasks**
- `play.py --policy runs/<run>/ckpt --exp f2_1v0_gru`: load checkpoint, all agents run policy. For GRU models, carry hidden state in the viewer loop and reset on `done`.
- Take over the `Tab`-selected agent with the keyboard whenever desired—this mixed human-agent mode is the prototype for Phase 5's human vs. bot mode.
- Display the selected agent's value estimate `V(s)` and action probabilities on the HUD. Seeing what the agent "thinks" is great for debugging.
- Support deterministic (argmax) or sampled execution: `--greedy`.

**Definition of done:** Trained agent picks up the flag and brings it to base in the viewer.

---

## Phase 2 Gate (do not move to Phase 3 until all are checked)

- [ ] Config, env, model, PPO, checkpoint, and RNN tests pass.
- [ ] Trainer learns on the toy task.
- [ ] **≥90% success on 1v0 (`ctf_pillars`) with GRU model** (RS WP2 criterion).
- [ ] Resuming from checkpoint matches uninterrupted training.
- [ ] TensorBoard curves and experiment notes (`documents/notes/phase2_experiments.md`) exist.
- [ ] AI watch mode works in viewer.

## Concepts to Understand

- PPO's clipped objective: why the "don't move too far" rule.
- GAE (0.8) and advantage normalization.
- Recurrent PPO: storing hidden states, `done` masking, why minibatches aren't split along time.
- Difference between `terminated` and `truncated`. Post-integration, timeout is `truncated` and score limit is `terminated` because time is not in the observation (`SIM_CONTRACT` v2).
- Why potential-based shaping does not alter the optimal policy.

## Notes Carried Forward to Phase 3

- Laser, respawn, and flag drop on carrier tag (state fields and stray logic prepared in Phase 1). **Ported from `main` during integration** (`src/sim/laser.py`); in Phase 3 we just set `agent.tagger.enabled: true`.
- Rule-based bots: used as opponents in 1v1 and 2v2.
- MAPPO (centralized critic) and constructing global state from sim state.
- FTW rewards: win/draw/loss + 13 event weights, transitioning from Phase 2 shaping.
