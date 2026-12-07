# Phase 2: Small Steps

> Detailed plan and rationale: [`phase2.md`](phase2.md). This document breaks that plan into **small, independently verifiable steps** and updates it to match the post-integration codebase (`SIM_CONTRACT` v2, obs 909, `src.*` paths).
> **Goal (Phase 2 gate):** ≥90% success on 1v0 `ctf_pillars` with the GRU model, and watch the trained agent in the viewer.

## How We Work

- **You write every step.** When stuck or finished, ask about "step X": I'll provide explanations, near-final code (in chat), and code review.
- Do not move to the next step until the current one is done. Every step has a **Check** line (a test or command to run); the step isn't done until it passes.
- `uv run pytest` must stay green after every step.
- **Commits:** a small commit after each step is recommended (at latest, at the end of each sub-phase). Use English commit messages, e.g., `feat(config): add TrainConfig and train.yaml`.
- **Branches:** create a feature branch like `phase2` from `main`, and open a PR per sub-phase (E1, E2). Changing `SIM_CONTRACT` requires both people's approval (E3).
- Each step is sized for ~30–90 minutes of work. If any feels too large, ask and we'll split it further.

## Progress

| Sub-phase | Steps |
| :--- | :--- |
| 0 · Verify integration | [ ] 0.1 · [ ] 0.2 · [ ] 0.3 · [ ] 0.4 |
| 2.1 · Experiment configs | [ ] 2.1.1 · [ ] 2.1.2 · [ ] 2.1.3 · [ ] 2.1.4 · [ ] 2.1.5 |
| 2.2 · Env additions | [ ] 2.2.1 · [ ] 2.2.2 · [ ] 2.2.3 · [ ] 2.2.4 · [ ] 2.2.5 · [ ] 2.2.6 |
| 2.3 · Network + distribution | [ ] 2.3.1 · [ ] 2.3.2 |
| 2.4 · PPO | [ ] 2.4.1 · [ ] 2.4.2 · [ ] 2.4.3 · [ ] 2.4.4 · [ ] 2.4.5 · [ ] 2.4.6 · [ ] 2.4.7 · [ ] 2.4.8 |
| 2.5 · Logging + checkpoints | [ ] 2.5.1 · [ ] 2.5.2 · [ ] 2.5.3 · [ ] 2.5.4 · [ ] 2.5.5 · [ ] 2.5.6 |
| 2.6 · First training (MLP) | [ ] 2.6.1 · [ ] 2.6.2 · [ ] 2.6.3 · [ ] 2.6.4 |
| 2.7 · 1D-CNN + GRU | [ ] 2.7.1 · [ ] 2.7.2 · [ ] 2.7.3 · [ ] 2.7.4 · [ ] 2.7.5 |
| 2.8 · AI watch mode | [ ] 2.8.1 · [ ] 2.8.2 · [ ] 2.8.3 |

---

## 0 · Verify Integration on Ubuntu

Before training, verify the simulation runs accurately and fast on GPU. Commands: [`../commands.md`](../commands.md).

### 0.1 Setup and tests
- **Do:** `git switch main && git pull` (if PR merged), `uv sync`, `uv run pytest`.
- **Check:** 92 tests pass, including `test_jax_gpu`.

### 0.2 Manual check in viewer
- **Do:** Run `uv run python scripts/play.py` and `--mode random --laser`. Test against [`../game_rules.md`](../game_rules.md) in order: pick up flag → bring to base (score) → touch own dropped flag (returns) → hit with laser (flag drops, agent respawns at own spawn after 2.5 s) → camera (C, right-click, wheel).
- **Check:** Everything behaves per rules. Note anything unexpected so we can look at it together.

### 0.3 SPS benchmark
- **Do:** Run the snippet in `commands.md` §5 with laser off and on, trying `num_envs` = 1024 / 4096 / 8192.
- **Check:** Numbers recorded in `memory.md`. We have a starting idea for `num_envs` during training.

### 0.4 Phase 2 branch
- **Do:** `git switch -c phase2` (from `main`).
- **Check:** `git status -sb` → `## phase2`.

---

## 2.1 · Experiment configs

**Why:** The 1v0 experiment needs different settings from the base config (1 agent, no opponents, short episode). Dozens of experiments will follow; we only want to write the diffs for each.

### 2.1.1 `configs/train.yaml` and `TrainConfig`
- **Do:** Create `configs/train.yaml` with `ppo`, `model`, `log` sections from `phase2.md` §2.1. Add `PPOConfig`, `ModelConfig`, `LogConfig`, `TrainConfig` to `src/configs/schema.py`, and add `train: TrainConfig` to `Configs`.
- **Note:** `load_all` reads `<field>.yaml` for every field in `Configs`, so the new file is picked up automatically.
- **Watch out:** Write `3.0e-4` in YAML (`3e-4` parses as a string). `Configs` must stay hashable (`test_hashable`) because it passes into `jit` as static—don't use lists in config.
- **Check:** Add assertions for `train` fields in `test_real_configs_load`, plus a wrong-type test (e.g., `lr: "fast"` → error).

### 2.1.2 `deep_merge(base, override)`
- **Do:** Pure function in `src/configs/loader.py` that recursively merges two dicts. Dicts merge recursively; everything else (numbers, strings, lists) is **replaced** by the value in `override`.
- **Why a separate step:** Verify merge semantics before mixing with file loading.
- **Check:** Tests: nested single field changes while siblings stay intact; `base` is not mutated (copied); lists are replaced, not concatenated.

### 2.1.3 `load_all(config_dir, experiment=None)`
- **Do:** Read all base YAMLs as raw dicts first; if `experiment` is given, `deep_merge` `configs/experiments/<name>.yaml` on top; **then** run strict `_build` validation at the end.
- **Why validate last:** So typos in override files also hit the same strict rules and report full key paths in error messages.
- **Check:** Tests: override changes one field and preserves others; unknown key in override → `ConfigError` (with path); missing experiment name → clear error.

### 2.1.4 `to_dict(cfg)`
- **Do:** `Configs` → nested dict (`dataclasses.asdict`).
- **Why:** The full resolved config used for training will be saved to checkpoints and run folders (2.5).
- **Check:** `to_dict` → write YAML → reload with `_build` → equals original object.

### 2.1.5 First experiment file
- **Do:** `configs/experiments/f2_1v0_mlp.yaml`: `team_size: 1`, `max_steps: 600` (60 s), `score_limit: 1`, `model.kind: mlp`. `opponents` arrives in 2.2.1; don't add it yet.
- **Check:** `load_all("configs", experiment="f2_1v0_mlp")` works (test).

---

## 2.2 · Env additions

**Why:** Prepare the env for the opponent-free 1v0 task and training logs. Observation and action layout **do not change**; `SIM_CONTRACT` stays v2.

### 2.2.1 `episode.opponents: active | none`
- **Do:** Add `opponents: str` to schema, validate values in env (not `active`/`none` → `ConfigError`). When `none`, Blue agents start `reset` with `alive = False`.
- **⚠ Pitfall (from code):** `src/sim/laser.py` → `respawn()` revives any dead agent whose timer is 0. If `opponents: none` is used with laser enabled, Blue agents would revive on tick 1. Either forbid combining both via `ConfigError` or only apply respawn to "in-play" agents. The latter fits Phase 3 better.
- **Check:** Tests: with `opponents: none`, Blue stays dead across 200 random steps (with laser off **and** on); Red's rays never see `enemy`. Add `opponents: none` to `f2_1v0_mlp.yaml`.

### 2.2.2 Remove unused reward fields
- **Do:** Remove `rewards.exploration_weight` and `rewards.cell_size_m` from schema and YAML.
- **Why:** The strict loader exists so unused settings aren't silently carried around.
- **Check:** Tests green; neither line remains in `environment.yaml`.

### 2.2.3 Progress shaping (potential-based)
- **Do:** Add `rewards.progress_weight`. In env, `Φ(s) = −distance(agent, target) / map_diagonal`. Target: enemy flag if not carrying, own base if carrying. Add `progress_weight · (γ·Φ(s′) − Φ(s))` to reward. Read `γ` from `train.ppo.gamma` (env has full `Configs`).
- **Watch out:**
  - Pick target from the state **at step start** and compute both `Φ(s)` and `Φ(s′)` using that same target; otherwise `Φ` jumps on flag pickup.
  - Compute `Φ(s′)` from the state **before auto-reset** (same place rewards are computed).
  - Shaping is 0 for dead/passive agents.
- **Check:** Tests: walking toward flag gets positive, walking away gets negative; with `γ = 1`, episode sum ≈ `progress_weight · (Φ_end − Φ_start)` (telescoping); with `progress_weight: 0`, reward matches previous behavior.

### 2.2.4 Decision: bootstrap on timeout (understanding + note only)
- **Topic:** Remaining time is not in the observation, so timeout (`truncated`) is not a true terminal state. Strictly, one should bootstrap with the final state's value, but auto-reset overwrites the final observation (`SIM_CONTRACT` → "Note for training").
- **Options:** (A) Treat `done = terminated | truncated`: simple, slightly biased, same as JaxMARL. (B) Include pre-reset observation in `info`: exact, but runs raycast twice.
- **Recommendation:** Start with **(A)** for 1v0. Once most episodes end in capture, the effect shrinks. If value loss behaves strangely, switch to (B).
- **Check:** Record the decision in one line in `phase2.md` and `memory.md`.

### 2.2.5 `LogWrapper`
- **Do:** `src/envs/wrappers.py`. Wrapper class around env: adds `episode_return`, `episode_length` (per agent) to state. On episode end, copies them to `returned_episode_return/length` and resets accumulators. Adds `success` to `info` (in 1v0: episode ended with `terminated`, i.e., capture).
- **Why:** Training metrics (mean return, success rate) read from here, keeping the core env clean.
- **Check:** `tests/test_wrappers.py`: `returned_episode_return` is accurate on a hand-crafted 3-step episode; `success = True` on capture, `False` on timeout; works under `jit(vmap)`.

### 2.2.6 Experiment config in viewer
- **Do:** Add `--exp <name>` to `scripts/play.py` (`load_all(..., experiment=...)`).
- **Check:** `uv run python scripts/play.py --exp f2_1v0_mlp` → single Red agent, no Blue (fine if drawn as dead), scoring ends and resets the match.

---

## 2.3 · Network + distribution

### 2.3.1 `MultiCategorical`
- **Do:** `src/models/distributions.py`. Logits arrive as `(…, 11)` and split by `action_dims = (3, 3, 3, 2)` into 4 heads. `sample(key) → (…, 4)`, `log_prob(a)` = sum over heads, `entropy()` = sum over heads. Handwritten with `jax.nn.log_softmax`, no `distrax`.
- **Check:** `tests/test_models.py`: `log_prob(sample())` == sum of manually computed head log-probs; samples fall in valid range per head; entropy on uniform logits = `3·log 3 + log 2 ≈ 3.989`.

### 2.3.2 MLP `ActorCritic`
- **Do:** `src/models/mlp.py` (`flax.linen`). Separate trunks for actor and critic: `909 → 256 → 256 → 11` and `909 → 256 → 256 → 1`. `tanh` activations, orthogonal init, `scale = 0.01` on final actor layer.
- **Why 0.01:** Keeps initial policy nearly uniform so the agent explores every action.
- **Check:** Shape test `(B, 909) → logits (B, 11), value (B,)`; initial entropy ≈ 3.989.

---

## 2.4 · PPO (MLP)

**Structure:** The tree in `phase2.md` §2.4. Write and test each piece individually, then assemble at the end.

### 2.4.1 Toy env
- **Do:** `src/envs/toy.py`: 1D reach-target. Observation `[pos, target]`, action left/right, reward and `terminated` on reaching target. Same interface as `CTFEnv`: `reset(key)`, `step(key, state, actions) → obs, state, reward, terminated, truncated, info`, `num_agents`, `obs_size`, `action_dims`.
- **Why:** Isolate sign, axis, and mask bugs in the trainer from CTF complexity. Should learn in seconds.
- **Check:** Tests: actions moving toward target give `terminated` and positive reward; `jit(vmap)` works.

### 2.4.2 `Transition` and rollout
- **Do:** `Transition(obs, action, log_prob, value, reward, done, valid)` in `src/training/ppo.py`, plus rollout running `vmap(env.step)` for `num_steps` via `lax.scan`. Flatten agent axis: `B = num_envs · N`.
- **Check:** Shape test on toy env: every field `(T, B, …)`; final observation `(B, obs_size)`.

### 2.4.3 GAE wiring
- **Do:** `last_value = critic(last_obs)`, `done` = env's `terminated | truncated` (2.2.4-A) broadcast to agents, `compute_gae(...)`.
- **Note:** In our env, `done_t` indicates that the observation returned at step `t` belongs to the **new episode**. `compute_gae` also cuts `V(s_{t+1})` bootstrapping via `done_t`, so both match.
- **Check:** Test on toy env that advantage does not leak across episode boundaries (rollout version of `test_gae.py::test_done_blocks_leak`).

### 2.4.4 PPO loss
- **Do:** `ppo_loss(params, batch)`: clipped actor loss, clipped value loss, entropy, advantage normalization inside minibatch. **Masked mean** using `valid` mask (passive Blue agent in 1v0 excluded from loss).
- **Check:** Tests: mutating rows with `valid = False` does not change loss or gradients; when parameters are unchanged, `ratio = 1` and `clip_frac = 0`.

### 2.4.5 Update step
- **Do:** `update_epochs × num_minibatches` loop (`lax.scan`), shuffling and splitting minibatches. `optax.chain(clip_by_global_norm, adam)` with linear LR decay via `anneal_lr`.
- **Check:** One update runs on toy env; metrics are finite.

### 2.4.6 `make_train`
- **Do:** `make_train(cfg, env) → (init_runner(key), train_chunk(runner))`. `train_chunk` is `jit`-compiled and runs `log.updates_per_chunk` updates. `RunnerState = (train_state, env_state, last_obs, key)`. Metrics: return, success rate, episode length, losses, entropy, `clip_frac`, `approx_kl`.
- **Why chunks:** So Python can log and save checkpoints between chunks (2.5).
- **Check:** Running twice with the same key gives bit-identical parameters (determinism).

### 2.4.7 Learning on toy task
- **Check:** Test: mean return increases markedly after training and success rate is high. **Do not move to CTF until this passes.**

### 2.4.8 CTF smoke test
- **Do:** Run `train_chunk` on `CTFEnv` with `f2_1v0_mlp` config and small settings (`num_envs = 8`, `num_steps = 16`, 2 updates).
- **Check:** Test: runs, metrics are finite, passive Blue agent's `valid` is always `False`.

---

## 2.5 · Logging + checkpoints

### 2.5.1 Dependency decision
- **Do:** Decide on `tensorboardX` + `tensorboard` (`phase2.md` proposal). If approved, `uv add tensorboardX tensorboard`, commit `pyproject.toml` and `uv.lock`.
- **Check:** `uv run python -c "import tensorboardX"`.

### 2.5.2 Run folder
- **Do:** Create `runs/<date>_<exp>/` and write `config.yaml` (`to_dict` output) inside. Add `runs/` to `.gitignore`.
- **Check:** Test (with `tmp_path`): folder and `config.yaml` created; reloading `config.yaml` gives the same `Configs`.

### 2.5.3 TensorBoard
- **Do:** Log metrics and SPS after every chunk. x-axis = env steps (`update × num_envs × num_steps`).
- **Check:** After a short run, curves appear in `uv run tensorboard --logdir runs/`.

### 2.5.4 Checkpoint save/load
- **Do:** `src/training/checkpoint.py` (`flax.serialization`): parameters, optimizer state, update count, env step, RNG key, config dict, `git rev-parse HEAD`, `SIM_CONTRACT` version. Keep a single constant in code (e.g., `SIM_CONTRACT_VERSION = "v2"`).
- **Check:** Tests: save → load → parameters bit-identical; loading with mismatched version → error.

### 2.5.5 Resuming (`--resume`)
- **Check:** Test: 4 chunks continuous training == "2 chunks + save + load + 2 chunks" (bit-identical parameters). Env state may also need to be saved or re-initialized; make the choice explicit in the test.

### 2.5.6 `scripts/train.py`
- **Do:** `--exp`, `--seed`, `--resume <run>`. Loop: chunk → log → checkpoint.
- **Check:** `uv run python scripts/train.py --exp f2_1v0_mlp` runs a few chunks and writes checkpoints, and `--resume` continues from where it stopped. Update `commands.md` §6 with real commands.

---

## 2.6 · First training: 1v0 MLP

### 2.6.1 Experiment log
- **Do:** `documents/notes/phase2_experiments.md`: record config name, step count, final success rate, duration, and observations for each run.

### 2.6.2 Sparse reward only
- **Do:** `ctf_open`, `progress_weight: 0`. See if it learns.
- **Watch out:** Wall penalty (−0.02/step) is on; the agent may learn to avoid walls before going to the flag. If anything looks odd, try `collision_penalty: 0.0` in this experiment and note it.

### 2.6.3 With progress shaping
- **Do:** Enable `progress_weight` and compare. Keep each change in its own experiment file.

### 2.6.4 Tune to target
- **Do:** Once `ctf_open` hits ≥90%, move to `ctf_pillars`. If stuck, check the "If stuck, check" list in `phase2.md` §2.6. You can pull 2.8.1 forward to watch what the agent is doing.
- **Check:** Results for both maps recorded in the experiment log.

---

## 2.7 · 1D-CNN + GRU

### 2.7.1 `ScannedRNN`
- **Do:** `src/models/rnn.py`: GRU over time axis via `nn.scan`, resetting hidden state on `done`.
- **Check:** Tests: output after `done` == output of freshly initialized GRU; T steps with `nn.scan` == T single-step calls.

### 2.7.2 Encoder
- **Do:** Split observation: rays `(90, 10)` → `Conv1D(32, k=5) → Conv1D(32, k=5) → flatten`; self-state `(9)` → `Dense(64)`. Concatenate → `Dense(256)` → GRU(256) → actor/critic heads.
- **Check:** Shape tests; test verifying 909-dim observation splits properly (rays `[:900]`, self-state `[900:]`).

### 2.7.3 Recurrent rollout
- **Do:** Carry hidden state in rollout carry, store initial state (`init_hstate`) at rollout start, reset based on `done`. Select MLP/GRU path via `model.kind`.
- **Check:** MLP path still passes all existing tests; rollout shape tests on GRU path.

### 2.7.4 Recurrent update
- **Do:** Split minibatches **along the env (actor) axis**, not the time axis. Re-process each sequence starting from `init_hstate`.
- **Check:** Learning test on toy env with GRU; determinism test.

### 2.7.5 Gate training
- **Do:** `configs/experiments/f2_1v0_gru.yaml`, `ctf_pillars` 1v0.
- **Check:** **≥90% success**, recorded in experiment log.

---

## 2.8 · AI watch mode

### 2.8.1 Policy loading
- **Do:** `scripts/play.py --policy runs/<run>/ckpt --exp <name>`: load checkpoint, all agents run policy. `--greedy` for most likely action.
- **Check:** Trained MLP agent picks up the flag and brings it to base in the viewer.

### 2.8.2 GRU state
- **Do:** For GRU models, carry hidden state in the viewer loop and reset at match end.
- **Check:** GRU agent plays in the viewer.

### 2.8.3 HUD and human takeover
- **Do:** Show selected agent's `V(s)` and action probabilities on HUD. Take over `Tab`-selected agent with keyboard.
- **Check:** Update `commands.md` §7 with real commands. **Phase 2 gate** (checklist at end of `phase2.md`) checked off.
