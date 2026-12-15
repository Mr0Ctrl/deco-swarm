# 04. Modular Agent Architecture, Recurrent PPO & Checkpoint Safety

**Navigation:** [Index](../README.md) | **Previous:** [03. Environment, Rewards & Curriculum](03_environment_rewards_and_curriculum.md) | **Next:** [05. Visualization & Interaction](05_visualization_and_interaction.md)

---

## 1. Modular Late-Fusion Network Design

Feeding raw panoramic raycasts and scalar telemetry into a single flat MLP (`src/models/mlp.py`, `ActorCritic`) works on open/simple maps, but lacks temporal memory for deep dead-end labyrinths. DECO-SWARM's recurrent policy (`src/models/rnn.py`, `RecurrentActorCritic`) uses a **modular late-fusion architecture** that separates heterogeneous modalities before fusing them into a `GRU` memory core:

```mermaid
flowchart TD
    RAYS["Panoramic Semantic Rays (90 x 10)"] --> CNN["Spatial Encoder (1D-CNN)"]
    EGO["Self & HUD Scalars (9,)"] --> MLP["Ego Encoder (MLP Adapter)"]
    MSG["Incoming Teammate Messages (Phase 3 MARL)"] -.-> ATTN["Permutation-Invariant Attention / Pooling"]
    CNN --> FUSE["Latent Fusion (Dense 256 + ReLU)"]
    MLP --> FUSE
    ATTN -.-> FUSE
    FUSE --> GRU["Recurrent Memory Core (GRU, 256-d)"]
    GRU --> ACT["Actor Head (Move + Strafe + Turn + Fire)"]
    GRU -.-> COMM["Communication Head (Phase 3 MARL)"]
    GRU --> CRIT["Value Head V(s) / CTDE Critic"]
```

### Implemented v2 Architecture (`src/models/rnn.py`, `kind: gru`)
- **Spatial Stream (`Encoder` 1D-CNN):** Treats the ordered `(90, 10)` panoramic rays as a 1D scan:
  `Conv1D(32, k=5, padding="VALID") → ReLU → Conv1D(32, k=5, padding="VALID") → ReLU → Flatten(82 × 32 = 2624)`. Using `VALID` padding avoids injecting artificial zero-distance walls at the left/right edges of the `120°` field of view.
- **Ego Stream (`Encoder` Self Adapter):** Projects the `9` scalar HUD & previous-action signals via `Dense(64) → ReLU`.
- **Latent Fusion:** Concatenates flattened ray features (`2624`) and ego features (`64`) into `Dense(256) → ReLU`.
- **Recurrent Belief Core (`ScannedRNN`):** Unrolls `nn.GRUCell(features=256)` over time with `nn.scan`, resetting `carry` to zeros whenever `resets[t]` is true. This gives the agent spatial memory to escape blind cul-de-sacs and remember flag/base locations outside its `120°` FOV.
- **Actor & Critic Heads:** Share the `Encoder + GRU` backbone, then split into:
  - **Actor:** `Dense(256) → ReLU → Dense(11)` (`MultiDiscrete([3, 3, 3, 2])`).
  - **Critic:** `Dense(256) → ReLU → Dense(1)` scalar value estimate $V(s)$.
- **Phase 3 MARL Extensions (Planned, dashed above):** Permutation-invariant **Attention / Pooling** over incoming teammate messages $m_t$, a continuous **Communication Head**, and a centralized **CTDE Critic** conditioned on global arena state during training.

### Parameter Breakdown & Model Footprint

#### 1. `RecurrentActorCritic` (`src/models/rnn.py`, `kind: gru`) — `1,224,716` parameters (`4.67 MiB` in `float32`)

| Module / Layer | Input → Output Shape | Kernel / Bias Shapes | Parameters | Share |
| :--- | :--- | :--- | ---: | ---: |
| **Spatial `Conv_0`** (`k=5, VALID, ReLU`) | `(90, 10) → (86, 32)` | `(5, 10, 32)` + `(32,)` | `1,632` | `0.1%` |
| **Spatial `Conv_1`** (`k=5, VALID, ReLU`) | `(86, 32) → (82, 32)` | `(5, 32, 32)` + `(32,)` | `5,152` | `0.4%` |
| **Ego `Dense_0`** (`ReLU`) | `(9,) → (64,)` | `(9, 64)` + `(64,)` | `640` | `0.1%` |
| **Latent Fusion `Dense_1`** (`ReLU`) | `(2688,) → (256,)` | `(2688, 256)` + `(256,)` | `688,384` | `56.2%` |
| **Memory `ScannedRNN` (`GRUCell(256)`)** | `(256,), carry (256,) → (256,)` | 6× `(256, 256)` + 4× `(256,)` | `394,240` | `32.2%` |
| **Actor Head** (`Dense(256) → Dense(11)`) | `(256,) → (256,) → (11,)` | `(256, 256)+(256,)` + `(256, 11)+(11,)` | `68,619` | `5.6%` |
| **Critic Head** (`Dense(256) → Dense(1)`) | `(256,) → (256,) → (1,)` | `(256, 256)+(256,)` + `(256, 1)+(1,)` | `66,049` | `5.4%` |
| **Total (`RecurrentActorCritic`)** | **`(909,) → (11,), (1,)`** | **26 parameter arrays** | **`1,224,716`** | **`100.0%`** |

- **Where the weights live:** Over half (`56.2%`) of the parameters sit in the **Latent Fusion** projection (`2624 + 64 = 2688 → 256`), and nearly a third (`32.2%`) sit in the **`GRUCell(256)`** gates (`r`, `z`, `n` across input and hidden projections). The 1D-CNN itself is lightweight (`6,784` params, `0.6%`) because weights are shared across all `90` ray positions.
- **Weight-only vs. Checkpoint size:** Raw `float32` parameters are `4.67 MiB`, while `Adam` training state stores weights + first/second moments (`~14.0 MiB` before `env_state` and `msgpack` overhead).

#### 2. `ActorCritic` Baseline (`src/models/mlp.py`, `kind: mlp`) — `600,588` parameters (`2.29 MiB` in `float32`)

Unlike the shared-backbone GRU model, the feed-forward baseline uses **two independent `tanh` MLPs** directly over the flat `909`-dim observation vector (no parameter sharing, no recurrent state):

| Trunk | Architecture | Parameters | Share |
| :--- | :--- | ---: | ---: |
| **Actor MLP** | `909 → 256 (tanh) → 256 (tanh) → 11` | `301,579` | `50.2%` |
| **Critic MLP** | `909 → 256 (tanh) → 256 (tanh) → 1` | `299,009` | `49.8%` |
| **Total (`ActorCritic`)** | **12 parameter arrays** | **`600,588`** | **`100.0%`** |

---

## 2. Pure-JAX Recurrent PPO & Memory Hygiene (`src/training/ppo.py`)

Training uses **Proximal Policy Optimization (PPO)** with **Generalized Advantage Estimation (GAE)** compiled end-to-end inside `jax.jit`:

1. **Rollout Collection:** `num_envs` (`512`) parallel environments step for `num_steps` (`128` macro-steps = `12.8 s` at `10 Hz`) inside `jax.lax.scan`, recording observations, actions, rewards, `done` flags, log-probabilities, value estimates, and initial carry `h0`.
2. **Advantage Estimation (`src/training/gae.py`):** GAE runs backward from $t = T - 1$ to $0$, weighting TD errors $\delta_t = r_t + \gamma V(s_{t+1})(1 - d_t) - V(s_t)$ by $\gamma \lambda$. Advantages are normalized across the **entire rollout buffer** via $(\text{adv} - \mu) / (\sigma + 10^{-8})$ (not per minibatch, which would distort gradient scales).
3. **Full-Rollout Sequence Updates:**
   - Minibatches shuffle across the **environment (`B`) axis** rather than breaking time steps, keeping full `128`-step trajectories intact for `ScannedRNN`.
   - `Encoder` runs in parallel over `(T, B_mb, ...)` inside `RecurrentActorCritic.__call__`, and `ScannedRNN` unrolls over `T = 128` with clipped policy loss, clipped value loss, entropy bonus, and global gradient norm clipping.
   - *(Note: On 8 GB GPUs like the RTX 3070 Laptop, `f2_1v0_gru.yaml` uses `num_minibatches: 8` instead of `4` so GRU sequence activations fit comfortably within VRAM. See [XLA / cuDNN Memory Notes](../notes/xla_cudnn_memory_warning.md) for compile-time autotune warnings.)*

| Hyperparameter | Baseline Value (`configs/train.yaml`) | Purpose |
| :--- | :--- | :--- |
| `num_envs × num_steps` | `512 × 128` (`65,536` steps/update) | Parallel rollouts and BPTT trajectory length |
| `lr` & `anneal_lr` | `Adam`, `3.0e-4` (linear decay to `0`) | Stable policy & value updates |
| `gamma` & `gae_lambda` | `0.99`, `0.95` | Balances long-horizon credit assignment with variance |
| `clip_eps` & `vf_coef` | `0.2`, `0.5` | Bounds policy step size and weights value regression |
| `ent_coef` & `max_grad_norm` | `0.01`, `0.5` | Sustains exploration and prevents recurrent gradient spikes |
| `update_epochs` & `num_minibatches` | `4`, `4` (`8` for GRU) | Passes and environment-axis minibatches per rollout |

> [!IMPORTANT]
> **Two Classic Recurrent PPO Rules:**
> 1. **Pre-Step Hidden State:** Store the initial hidden state `h0` **before** unrolling the rollout/minibatch so BPTT starts from the exact carry state that generated step `0`.
> 2. **Episode Boundary Masking:** Whenever an episode finishes (`resets[t] = True`), zero out the hidden state (`jnp.where(resets[:, None], 0, carry)`) so memories from a finished match never leak into a new match.

---

## 3. Atomic Checkpoints, Resume & Fine-Tuning (`src/training/checkpoint.py`)

### 3.1 Implemented Now (Phase 2)
- **Bit-Identical Full-State Resume (`--resume <run_dir>`):** Atomically writes `ckpt/latest.msgpack` and `ckpt/latest.json` between JIT chunks (`updates_per_chunk: 50`). Stores `train_state` (weights + Adam optimizer state + step), `env_state` (in-flight arenas), `last_obs`, `hstate`, `last_done`, `key`, and `SIM_CONTRACT_VERSION` (`"v2"`). Resuming `"2 chunks + save + load + 2 chunks"` matches `"4 chunks"` bit-identically.
- **Weight-Only Fine-Tuning (`--init-from <run_dir>`):** Loads trained policy weights (`load_policy`) into a **new** run directory with a fresh optimizer, fresh LR schedule, and updated config/curriculum—ideal for fine-tuning an existing model after changing `agent.yaml` or curriculum settings.

### 3.2 Planned Phase 3 Hardening: 5-Rule Collapse Recovery
For multi-agent curriculum and self-play runs, the checkpoint pipeline is designed to expand into a **5-rule protection system** on every epoch:

```mermaid
flowchart LR
    ROLL["Collect Rollouts"] --> R1["1. Promotion Graduation Save?"]
    R1 --> UPD["2. Run PPO Update"]
    UPD --> R3["3. Stage-Scoped Milestone?"]
    R3 --> R4["4. Intra-Stage Collapse Rollback?"]
    R4 --> R5["5. Periodic / Latest / Final Save"]
```

1. **Stage Graduation Snapshot:** Immediately save `graduated_stage_X` before the next gradient update when promoting stages.
2. **Stage-Scoped Milestones:** Save only when a stage's eval window is full, clears `>= 70%`, and beats that stage's previous peak by `+10%`.
3. **Intra-Stage Collapse Rollback:** If a stage already reached `>= 70%` peak after `>= 40` episodes and suddenly drops `<= 20%`, restore that stage's best weights and halve the learning rate (`lr *= 0.5`).
4. **Periodic & Resume Checkpoints:** Full-state snapshots at fixed step intervals.
5. **Rolling `latest` & `final` Snapshots:** Clean final artifacts on exit.

---

**Navigation:** [Index](../README.md) | **Previous:** [03. Environment, Rewards & Curriculum](03_environment_rewards_and_curriculum.md) | **Next:** [05. Visualization & Interaction](05_visualization_and_interaction.md)
