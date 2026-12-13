"""Tiny 1D env with a known solution, used to validate the PPO trainer apart from CTF."""
from typing import NamedTuple

import jax
import jax.numpy as jnp


class ToyState(NamedTuple):
    pos: jax.Array # (1,) int32 cell of the agent
    target: jax.Array # (1,) int32 cell to reach
    step: jax.Array # () int32


class ReachTargetEnv:
    """Walk left/right on a line of `size` cells until standing on the target.

    Same interface as CTFEnv: reset/step, num_agents, obs_size, action_dims, auto-reset.
    Optimal policy: always step toward the target. Random policy often times out.
    """

    def __init__(self, size=8, max_steps=20, step_penalty=0.01, hide_target=False):
        """hide_target: the target is shown only on the first step, so it must be remembered (GRU test)."""
        self.size, self.max_steps, self.step_penalty = size, max_steps, step_penalty
        self.hide_target = hide_target
        self.num_agents = 1
        self.obs_size = 2
        self.action_dims = (2,)    # 0 = left, 1 = right

    def _obs(self, s):
        scale = self.size - 1
        target = s.target / scale
        if self.hide_target:
            target = jnp.where(s.step == 0, target, -1.0)   # -1 = "not shown"
        return jnp.stack([s.pos / scale, target], axis=-1).astype(jnp.float32)   # (1, 2)

    def reset(self, key):
        k_pos, k_off = jax.random.split(key)
        pos = jax.random.randint(k_pos, (1,), 0, self.size)
        target = (pos + jax.random.randint(k_off, (1,), 1, self.size)) % self.size   # never on start
        state = ToyState(pos, target, jnp.array(0, jnp.int32))
        return self._obs(state), state

    def step(self, key, state, actions):
        move = jnp.where(actions[:, 0] == 1, 1, -1)
        pos = jnp.clip(state.pos + move, 0, self.size - 1)
        reached = pos == state.target
        reward = jnp.where(reached, 1.0, -self.step_penalty).astype(jnp.float32)
        step = state.step + 1
        terminated = jnp.all(reached)
        truncated = (step >= self.max_steps) & ~terminated
        state = ToyState(pos, state.target, step)

        done = terminated | truncated                      # auto-reset like CTFEnv
        _, reset_state = self.reset(key)
        state = jax.tree.map(lambda r, s: jnp.where(done, r, s), reset_state, state)
        return self._obs(state), state, reward, terminated, truncated, {}
