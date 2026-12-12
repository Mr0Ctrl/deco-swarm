"""Feed-forward actor-critic (Phase 2 baseline, no memory)."""
from typing import Sequence

import flax.linen as nn
import jax.numpy as jnp
import numpy as np
from flax.linen.initializers import constant, orthogonal

from .distributions import ACTION_DIMS


def _dense(x, features, scale):
    return nn.Dense(features, kernel_init=orthogonal(scale), bias_init=constant(0.0))(x)


class ActorCritic(nn.Module):
    """obs (B, obs_size) -> logits (B, sum(action_dims)), value (B,).

    Separate actor and critic trunks so their gradients don't interfere.
    """
    action_dims: Sequence[int] = ACTION_DIMS
    hidden: int = 256

    @nn.compact
    def __call__(self, obs):
        a = obs
        for _ in range(2):
            a = jnp.tanh(_dense(a, self.hidden, np.sqrt(2)))
        logits = _dense(a, sum(self.action_dims), 0.01)       # ~0 logits -> near-uniform initial policy

        v = obs
        for _ in range(2):
            v = jnp.tanh(_dense(v, self.hidden, np.sqrt(2)))
        value = _dense(v, 1, 1.0)[..., 0]
        return logits, value
