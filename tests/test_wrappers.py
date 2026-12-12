from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.configs import compile_arena, deep_merge, from_dict, load_all, to_dict
from src.envs import CTFEnv, LogWrapper
from src.sim.state import BLUE, CARRIED

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
BASE = load_all(CONFIGS)
ARENA = compile_arena(CONFIGS / "maps" / "ctf_open.yaml", BASE.simulation.physics)


def make(override):
    return LogWrapper(CTFEnv(from_dict(deep_merge(to_dict(BASE), override)), ARENA))


def noop(env):
    return jnp.zeros((env.num_agents, 4), jnp.int32)


def test_three_step_episode_return():
    # progress shaping makes even standing still give small non-zero rewards to sum up
    env = make({"environment": {"episode": {"max_steps": 3}, "rewards": {"progress_weight": 1.0}}})
    _, state = env.reset(jax.random.key(0))
    total = jnp.zeros(env.num_agents)
    for i in range(3):
        _, state, r, term, trunc, info = env.step(jax.random.key(i + 1), state, noop(env))
        total = total + r
    assert bool(trunc) and bool(info["returned_episode"]) and not bool(info["success"])
    assert float(jnp.abs(total).sum()) > 0                       # the test really sums something
    np.testing.assert_allclose(info["returned_episode_return"], total, rtol=1e-6)
    assert int(info["returned_episode_length"]) == 3
    assert float(jnp.abs(state.episode_return).max()) == 0 and int(state.episode_length) == 0


def test_capture_counts_as_success():
    env = make({"environment": {"episode": {"opponents": "none", "team_size": 1, "score_limit": 1}}})
    _, state = env.reset(jax.random.key(0))
    s = state.env_state
    s = s._replace(pos=s.pos.at[0].set(ARENA.base[0, :2]),          # red_0 in its base, carrying blue flag
                   flag_state=s.flag_state.at[BLUE].set(CARRIED),
                   flag_carrier=s.flag_carrier.at[BLUE].set(0))
    _, _, _, term, _, info = env.step(jax.random.key(1), state._replace(env_state=s), noop(env))
    assert bool(term) and bool(info["success"]) and bool(info["returned_episode"])


def test_jit_vmap():
    env = make({})
    keys = jax.random.split(jax.random.key(0), 8)
    _, state = jax.vmap(env.reset)(keys)
    acts = jnp.zeros((8, env.num_agents, 4), jnp.int32)
    _, state, *_ = jax.jit(jax.vmap(env.step))(keys, state, acts)
    assert state.episode_return.shape == (8, env.num_agents)
    assert state.episode_length.tolist() == [1] * 8