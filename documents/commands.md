# DECO-SWARM Commands

> Commands for setup, testing, running the simulation, training, and evaluating agents. Written for Ubuntu 22.04 + NVIDIA GPU. All commands are run from the **repository root directory**.
> Game rules: [`game_rules.md`](game_rules.md). Environment technical interface: [`SIM_CONTRACT.md`](SIM_CONTRACT.md).

| Section | Status |
| :--- | :--- |
| 1–5: Setup, tests, simulation, config, speed benchmark | ✅ Working |
| 6: Training | ✅ Works (Phase 2.4–2.5) |
| 7: Testing a trained agent | ⏳ Not yet implemented (Phase 2.8) |

---

## 1. Setup

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh        # if uv is not installed (reopen terminal afterward)
git switch integration                                 # or if merged: git switch main
uv sync                                                # Python 3.12 + all dependencies (versions from uv.lock)
uv run python -c "import jax; print(jax.devices())"   # should show CudaDevice
```

- If `nvidia-smi` does not work, install the driver first: `sudo ubuntu-drivers install`.
- `uv sync` installs the project as the `src` package, so `from src.envs import CTFEnv` works from anywhere. (If using `pip` + `venv`, you can also install via `pip install -r requirements.txt`.)
- To add a new dependency: `uv add <package>`. This updates `pyproject.toml` and `uv.lock`; commit both.

## 2. Tests

```bash
uv run pytest                          # all tests
uv run pytest -q                       # compact output
uv run pytest tests/test_laser.py -v   # single file, with test names
uv run pytest -k capture               # tests matching "capture" in name
uv run pytest -x                       # stop at first failure
```

- `test_jax_gpu` fails if no GPU is available. This is intentional: it catches broken CUDA setups early.
- `tests/conftest.py` puts XLA into deterministic mode so determinism tests can compare bit-exact results.

## 3. Running the Simulation (Viewer)

```bash
uv run python scripts/play.py                                   # play with keyboard (ctf_pillars, 2v2)
uv run python scripts/play.py --map ctf_open                    # different map
uv run python scripts/play.py --mode random                     # all agents act randomly while you watch
uv run python scripts/play.py --mode random --laser             # laser enabled
uv run python scripts/play.py --team-size 3 --agent 2           # 3v3, control red_2
uv run python scripts/play.py --exp f2_1v0_mlp --map ctf_open   # experiment config (1v0, no opponents)
```

**Options**

| Option | Default | Description |
| :--- | :--- | :--- |
| `--mode human` / `random` | `human` | `human`: you control the selected agent, others stand still. `random`: all agents act randomly. |
| `--map <name>` | `ctf_pillars` | `configs/maps/<name>.yaml` |
| `--team-size 1..5` | value in config (`2`) | Number of agents per team |
| `--agent <i>` | `0` | Initially controlled/watched agent (`0` = `red_0`) |
| `--laser` | off | Enables the laser even if disabled in config (does not modify config file) |
| `--seed <n>` | `0` | Seed for random spawns and random actions |
| `--max-frames <n>` | `0` (unlimited) | Exits after `n` frames |

**Controls**

| Key | Action |
| :--- | :--- |
| W / S | Forward / backward |
| A / D | Strafe left / right |
| Q / E or ← / → | Turn left / right |
| Space | Fire (only when laser is enabled) |
| Tab | Switch to next agent |
| C | Toggle camera follow on selected agent |
| F1 | Show / hide selected agent's rays |
| F2 | Reset match |
| Mouse wheel | Zoom in / out |
| Right-click + drag | Pan camera |
| Esc | Quit |

- The viewer draws 60 frames per second and advances one physics tick per frame. Actions are read 10 times per second, matching the agents.
- Scores are printed to the terminal on captures and at match end.
- Short headless run (without opening a window), e.g. on a server:
  ```bash
  SDL_VIDEODRIVER=dummy uv run python scripts/play.py --mode random --laser --max-frames 300
  ```

## 4. Modifying Configs

All settings are under `configs/`, with units in meters and seconds:

| File | Contents |
| :--- | :--- |
| `agent.yaml` | Body (radius, speed), perception (ray count, FOV, range), laser (`enabled`, range, cooldown) |
| `environment.yaml` | Match (`max_steps`, `action_repeat`, `team_size`, `score_limit`), rules, rewards |
| `simulation.yaml` | Physics (`tick_hz`, collision iterations), fixed array sizes |
| `render.yaml` | Window and camera (`pixels_per_meter`, zoom) |
| `maps/*.yaml` | Maps |

Common edits:
- Permanently enable the laser: `agent.yaml` → `tagger.enabled: true`
- Disable wall collision penalty: `environment.yaml` → `rewards.collision_penalty: 0.0`
- Time limit only (no score limit): `environment.yaml` → `episode.score_limit: null`

The loader is strict: unknown keys, missing keys, or wrong types raise an error with the config path, e.g. `agent.body: unknown keys ['radius_mm']`. Maps are checked for symmetry and validity on load. If you get a config error, check the path in the error message first.

## 5. Using the Environment from Python and Speed Benchmark (SPS)

**Basic usage**

```python
import jax
from src.configs import compile_arena, load_all
from src.envs import CTFEnv

cfg = load_all("configs")
env = CTFEnv(cfg, compile_arena("configs/maps/ctf_pillars.yaml", cfg.simulation.physics))

obs, state = env.reset(jax.random.key(0))            # obs: (N, 909)
actions = jax.numpy.zeros((env.num_agents, 4), int)  # [fwd/back, strafe, turn, fire]
obs, state, reward, terminated, truncated, info = env.step(jax.random.key(1), state, actions)

# thousands of envs in parallel: jax.jit(jax.vmap(env.step))
```

**Speed benchmark:** Decision steps per second (4096 envs, 100 steps):

```bash
uv run python - <<'EOF'
import time, jax, jax.numpy as jnp
from src.configs import compile_arena, load_all
from src.envs import CTFEnv

B, T = 4096, 100                                     # parallel envs, measured steps
cfg = load_all("configs")
env = CTFEnv(cfg, compile_arena("configs/maps/ctf_pillars.yaml", cfg.simulation.physics))
step, dims = jax.vmap(env.step), jnp.array(env.action_dims)

@jax.jit
def run(key):
    _, state = jax.vmap(env.reset)(jax.random.split(key, B))
    def body(carry, k):
        state, acc = carry
        k1, k2 = jax.random.split(k)
        actions = jax.random.randint(k1, (B, env.num_agents, 4), 0, dims)
        obs, state, reward, *_ = step(jax.random.split(k2, B), state, actions)
        return (state, acc + obs.sum() + reward.sum()), None   # if obs is unused, XLA removes raycast
    (_, acc), _ = jax.lax.scan(body, (state, 0.0), jax.random.split(key, T))
    return acc

run(jax.random.key(0)).block_until_ready()          # first call: compilation
t0 = time.perf_counter(); run(jax.random.key(1)).block_until_ready(); dt = time.perf_counter() - t0
print(f"{jax.default_backend()}: {B} env x {T} steps -> {B * T / dt:,.0f} decision steps/s")
EOF
```

- Using `obs` in the benchmark is important. Otherwise XLA treats the raycast calculation as dead code and eliminates it, producing an artificially high number.
- To benchmark with the laser enabled, first set `tagger.enabled: true` in `agent.yaml`.
- One decision step equals 6 physics ticks. Multiply the result by 6 for the tick rate.

## 6. Training

```bash
uv run python scripts/train.py --exp f2_1v0_mlp --map ctf_open     # new run: 1v0 task, MLP model
uv run python scripts/train.py --exp f2_1v0_mlp --map ctf_open --seed 1 --max-chunks 2   # short try
uv run python scripts/train.py --exp f2_1v0_curriculum --curriculum nav_1v0   # map curriculum, easy -> hard
uv run python scripts/train.py --exp f2_1v0_gru --curriculum nav_1v0          # same with 1D-CNN + GRU memory
uv run python scripts/train.py --resume runs/<run>                  # continue from the last checkpoint
uv run tensorboard --logdir runs/                                   # live curves at http://localhost:6006
```

- Experiment settings live in `configs/experiments/<exp>.yaml` and override the base config. PPO settings are in `configs/train.yaml`.
- One **chunk** = `train.log.updates_per_chunk` PPO updates in one jit call. After each chunk the script logs, checkpoints and prints one line.
- `Ctrl+C` is safe: the last finished chunk is checkpointed, continue with `--resume`. On resume, config, map and seed come from the run folder.
- Each run creates `runs/<date>-<time>_<exp>/` (git-ignored):
  - `config.yaml`: fully resolved config
  - `metrics.csv`: one row per update
  - `curves.png`: matplotlib summary, rewritten at the end of each session
  - `tb/`: TensorBoard
  - `ckpt/latest.msgpack` + `latest.json`: full training state + metadata (git commit, `SIM_CONTRACT` version, exp, map, seed)
- Metrics:
  - `return`, `success_rate`, `ep_len`: blank when no episode ended in that update
  - `entropy`, `loss/*`, `approx_kl`, `clip_frac`
  - `sps`: env steps per second; the first chunk includes compile time
- **Curriculum** (`--curriculum <name>` = `configs/curricula/<name>.yaml`):
  - Stages of maps, easy -> hard. Each env draws its next map on reset: `1 - replay` on the current stage's training maps, `replay` on earlier stages' maps.
  - Held-out `eval` maps are never trained on. After every chunk each one is played for `eval_envs` episodes (sampled actions).
  - Stage `k -> k+1` when training success on stage `k` (last half of the chunk, at least `min_episodes`) **and** every eval map of stage `k` reach `advance_at`.
  - The current stage is saved in the checkpoint, so `--resume` continues there. Extra outputs: `curriculum.yaml`, `curriculum.csv` (stage, per-map train success `train/<map>`, `eval/<map>`), `curriculum.png`.
  - A plain `--map` run is a one-stage curriculum internally.
  - `nav_1v0` stages (eval maps in brackets):
    - `open`
    - `single_obstacle` (s101–s104 [s105])
    - `multi_obstacle` (s201–s204 + ctf_pillars [s205])
    - `corridors` (s301–s304 [s305])
    - `dead_ends` (s401–s404 + 16 generated [s405, s4_eval_center_trap])
  - `max_chunks_per_stage`: move on after N chunks even if the gate is not met, so a too-hard eval map can't stall the run (logged as "time limit").
  - Dead-end maps are generated: `uv run python scripts/generate_maps.py [--count 16 --seed 0 --prefix s4_gen]` (`src/configs/mapgen.py`).
    - Each map is reproducible from the seed in its header.
    - Rules: rotate_180 symmetry, at least 3 m between walls, flags reachable.
    - `tests/test_maps.py` checks every map in `configs/maps/` (compiles + every spawn can reach the enemy flag).
  - `total_timesteps` is rounded up to whole chunks, so the lr schedule ends exactly at the last update.
- **Models** (`train.model.kind`):
  - `mlp`: feed-forward, no memory, ~240k SPS.
  - `gru`: 1D-CNN over the 90 rays + GRU memory (`src/models/rnn.py`), ~38k SPS on the RTX 4060 Laptop.
    - Minibatches are whole 128-step sequences, re-run from the memory at the rollout start.
    - `num_minibatches: 8` in `f2_1v0_gru.yaml`: 4 runs out of memory on an 8 GB GPU.
- Code:
  - `src/training/ppo.py` (`make_train`)
  - `src/training/curriculum.py` (stages, map probabilities, held-out eval)
  - `src/training/run_log.py` (run folder, TensorBoard, CSV, plot)
  - `src/training/checkpoint.py`
- Tests: `uv run pytest tests/test_ppo.py tests/test_checkpoint.py tests/test_curriculum.py`.
- Phase 2 gate: **≥90% success** on `ctf_pillars` 1v0 with the GRU model.

## 7. Testing a Trained Agent

```bash
uv run python scripts/play.py --policy runs/<run>                    # watch the policy (sampled actions)
uv run python scripts/play.py --policy runs/<run> --greedy           # most likely action at each step
uv run python scripts/play.py --policy runs/<run> --map ctf_pillars  # same policy on another map
```

- MLP and GRU runs both work. For a GRU the viewer carries each agent's memory and wipes it at every new match (`F2` too).
- Config and map come from the run itself (`ckpt/latest.json`), so the viewer env matches training. `--exp` can't be combined with `--policy`; `--map` and `--team-size` can override.
- All agents play using the policy (parameter sharing). `Tab` selects an agent, `H` hands it to the keyboard and back (mixed human + agent mode).
- The HUD shows the selected agent's value estimate `V(s)`, its episode return, and the probability of each choice per action head (move / strafe / turn / fire).
- Sampled vs greedy: training samples, so sampled play is what the curves measured. Greedy is usually cleaner but can get stuck in loops.
- A standalone evaluation command for measuring success rate over many matches is not implemented yet. `src/eval/` is reserved for this.
