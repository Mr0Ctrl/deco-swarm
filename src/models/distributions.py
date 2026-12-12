"""Multi-discrete action distribution: one independent categorical per action head."""
import jax
import jax.numpy as jnp
import numpy as np

ACTION_DIMS = (3, 3, 3, 2)  # move, strafe, turn, fire (SIM_CONTRACT)


class MultiCategorical:
    """Logits (..., sum(dims)) split into one categorical per head.

    Heads are independent, so the joint log-prob and entropy are sums over heads.
    Built inside jitted code from network logits; not a PyTree, never crosses a jit boundary.
    """

    def __init__(self, logits, dims=ACTION_DIMS):
        self.dims = tuple(dims)
        splits = np.cumsum(self.dims)[:-1].tolist()
        self.log_probs = [jax.nn.log_softmax(l, axis=-1) for l in jnp.split(logits, splits, axis=-1)]

    def sample(self, key):
        """(..., num_heads) int32."""
        keys = jax.random.split(key, len(self.dims))
        return jnp.stack([jax.random.categorical(k, lp, axis=-1)
                          for k, lp in zip(keys, self.log_probs)], axis=-1).astype(jnp.int32)

    def mode(self):
        """Most likely action per head (greedy play)."""
        return jnp.stack([jnp.argmax(lp, axis=-1) for lp in self.log_probs], axis=-1).astype(jnp.int32)

    def log_prob(self, actions):
        """actions (..., num_heads) -> (...): sum of head log-probs."""
        return sum(jnp.take_along_axis(lp, actions[..., i:i + 1], axis=-1)[..., 0]
                   for i, lp in enumerate(self.log_probs))

    def entropy(self):
        """(...): sum of head entropies; max = sum(log dims)."""
        return sum(-jnp.sum(jnp.exp(lp) * lp, axis=-1) for lp in self.log_probs)
