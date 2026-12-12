from typing import NamedTuple

import jax
import jax.numpy as jnp

from src.sim.state import EnvState

class LogEnvState(NamedTuple):
    env_state: EnvState
    episode_return: jax.Array # (N, ) reward summed over the running episode
    episode_length: jax.Array # ()   decisions in the running episode
    returned_episode_return: jax.Array # (N,) return of the last finished episode
    returned_episode_length: jax.Array # ()   length of the last finished episode


class LogWrapper:
    """Adds episode return/length/success bookkeeping to an env, without touching the env itself.

    Everything is a pure function of (key, state, actions), so it works under jit/vmap like the env.
    """

    def __init__(self, env):
        self._env = env

    def __getattr__(self, name):
        # forward everything else (num_agents, obs_size, action_dims, team, cfg, ...) to the env
        return getattr(self._env, name)
    
    def reset(self, key):
        obs, env_state = self._env.reset(key)
        n = self._env.num_agents
        zeros_n, zero = jnp.zeros(n, jnp.float32), jnp.array(0, jnp.int32)
        return obs, LogEnvState(env_state, zeros_n, zero, zeros_n, zero)
    
    def step(self, key, state: LogEnvState, actions):
        obs, env_state, reward, terminated, truncated, info = self._env.step(key, state.env_state, actions)
        done = terminated | truncated
        ret = state.episode_return + reward
        length = state.episode_length + 1
        state = LogEnvState(
            env_state=env_state,
            episode_return=jnp.where(done, 0.0, ret),                   # restart the counters
            episode_length=jnp.where(done, 0, length),
            returned_episode_return=jnp.where(done, ret, state.returned_episode_return),
            returned_episode_length=jnp.where(done, length, state.returned_episode_length),
        )
        info = {
            **info,
            "returned_episode": done, # mask: an episode ended at this step
            "returned_episode_return": state.returned_episode_return,
            "returned_episode_length": state.returned_episode_length,
            "success": terminated, # 1v0: ended by capture
        }
        return obs, state, reward, terminated, truncated, info