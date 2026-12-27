"""Recurrent actor-critic: 1D-CNN over the ray fan + GRU memory."""
import functools
from typing import Sequence

import flax.linen as nn
import jax.numpy as jnp
import numpy as np

from src.sim.raycast import RAY_FEATURES

from .distributions import ACTION_DIMS
from .mlp import _dense

class ScannedRNN(nn.Module):
    """GRU unrolled over time with nn.scan (same weights at every step).
    
    carry (B, H), x = (inputs (T, B, F), resets (T, B))
    resets[t] = True means a new episode starts at step t.
    """
    hidden: int = 256
    cell: str = "gru" # gru | lstm (LSTM carry = [c, h] concatenated: (B, 2H))

    @functools.partial(nn.scan, variable_broadcast="params", in_axes=0, out_axes=0, split_rngs={"params": False})
    @nn.compact
    def __call__(self, carry, x):
        inputs, resets = x
        carry = jnp.where(resets[:, None], jnp.zeros_like(carry), carry)
        if self.cell == "lstm":
            c, h = jnp.split(carry, 2, axis=-1)
            (c, h), y = nn.OptimizedLSTMCell(features=self.hidden)((c, h), inputs)
            carry = jnp.concatenate([c, h], axis=-1)
        else:
            carry, y = nn.GRUCell(features=self.hidden)(carry, inputs)
        return carry, y

    @staticmethod
    def initialize_carry(batch_size, hidden, cell="gru"):
        width = 2 * hidden if cell == "lstm" else hidden
        return jnp.zeros((batch_size, width), jnp.float32)
    
def split_obs(obs, num_rays, ray_features = RAY_FEATURES):
    n = num_rays * ray_features
    return obs[..., :n].reshape(obs.shape[:-1] + (num_rays, ray_features)), obs[..., n:]


class Encoder(nn.Module):
    num_rays: int = 90
    embed: int = 256

    @nn.compact
    def __call__(self, obs):
        if self.num_rays == 0:
            feats = obs
        else:
            rays, selfs = split_obs(obs, self.num_rays)
            lead = rays.shape[:-2]
            x = rays.reshape((-1,) + rays.shape[-2:])                  # Conv wants (batch, length, channels)
            for _ in range(2):
                x = nn.Conv(32, kernel_size=(5,), padding="VALID")(x) # VALID: no fake zero rays at the edges
                x = nn.relu(x)
            x = x.reshape(lead + (-1,))
            s = nn.relu(_dense(selfs, 64, np.sqrt(2)))
            feats = jnp.concatenate([x, s], axis=-1)
        return nn.relu(_dense(feats, self.embed, np.sqrt(2)))
    

class RecurrentActorCritic(nn.Module):
    """Actor and critic share the encoder and the GRU (one memory), then split into two heads."""
    action_dims: Sequence[int] = ACTION_DIMS
    hidden: int = 256
    num_rays: int = 90
    cell: str = "gru"

    @nn.compact
    def __call__(self, carry, x):
        obs, resets = x
        emb = Encoder(self.num_rays, self.hidden)(obs)
        carry, h = ScannedRNN(self.hidden, self.cell)(carry, (emb, resets))

        a = nn.relu(_dense(h, self.hidden, np.sqrt(2)))
        logits = _dense(a, sum(self.action_dims), 0.01)
        v = nn.relu(_dense(h, self.hidden, np.sqrt(2)))
        value = _dense(v, 1, 1.0)[..., 0]
        return carry, logits, value
    
    def initial_carry(self, batch_size):
        return ScannedRNN.initialize_carry(batch_size, self.hidden, self.cell)