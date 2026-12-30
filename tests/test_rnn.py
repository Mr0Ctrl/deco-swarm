"""2.7.1 ScannedRNN and 2.7.2 CNN encoder + recurrent actor-critic."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.models import MultiCategorical, RecurrentActorCritic, ScannedRNN
from src.models.rnn import split_obs

H = 16


def rnn_and_params(cell="gru", T=5, B=3, F=4):
    rnn = ScannedRNN(H, cell)
    x = (jnp.zeros((T, B, F)), jnp.zeros((T, B), bool))
    params = rnn.init(jax.random.key(0), ScannedRNN.initialize_carry(B, H, cell), x)
    return rnn, params


def width(cell):
    return 2 * H if cell == "lstm" else H                       # LSTM carry = [c, h]


# ---- 2.7.1 ----
@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_reset_equals_fresh_carry(cell):
    rnn, params = rnn_and_params(cell)
    inputs = jax.random.normal(jax.random.key(1), (5, 3, 4))
    resets = jnp.zeros((5, 3), bool).at[0].set(True)            # new episode at t=0
    old = jax.random.normal(jax.random.key(2), (3, width(cell)))          # leftover memory of the last episode
    _, y_reset = rnn.apply(params, old, (inputs, resets))
    _, y_fresh = rnn.apply(params, ScannedRNN.initialize_carry(3, H, cell), (inputs, jnp.zeros((5, 3), bool)))
    np.testing.assert_allclose(y_reset, y_fresh, atol=1e-6)
    _, y_keep = rnn.apply(params, old, (inputs, jnp.zeros((5, 3), bool)))
    assert not np.allclose(y_keep, y_fresh)                     # without reset the memory matters


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_scan_equals_single_steps(cell):
    """Rollout runs T=1 steps, training runs the whole sequence: both must agree."""
    rnn, params = rnn_and_params(cell)
    inputs = jax.random.normal(jax.random.key(1), (5, 3, 4))
    resets = jax.random.bernoulli(jax.random.key(3), 0.3, (5, 3))
    carry0 = jax.random.normal(jax.random.key(2), (3, width(cell)))
    carry_all, y_all = rnn.apply(params, carry0, (inputs, resets))
    carry, ys = carry0, []
    for t in range(5):
        carry, y = rnn.apply(params, carry, (inputs[t:t + 1], resets[t:t + 1]))
        ys.append(y[0])
    np.testing.assert_allclose(jnp.stack(ys), y_all, atol=1e-5)
    np.testing.assert_allclose(carry, carry_all, atol=1e-5)


# ---- 2.7.2 ----
def test_split_obs_layout():
    obs = jnp.arange(2 * 909, dtype=jnp.float32).reshape(2, 909)
    rays, selfs = split_obs(obs, 90)
    assert rays.shape == (2, 90, 10) and selfs.shape == (2, 9)
    assert rays[1, 7, 3] == obs[1, 7 * 10 + 3] and np.array_equal(selfs, obs[:, 900:])


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_recurrent_shapes_and_initial_entropy(cell):
    T, B = 4, 6
    net = RecurrentActorCritic(hidden=32, cell=cell)
    x = (jax.random.uniform(jax.random.key(0), (T, B, 909)), jnp.zeros((T, B), bool))
    params = net.init(jax.random.key(1), net.initial_carry(B), x)
    carry, logits, value = net.apply(params, net.initial_carry(B), x)
    assert carry.shape == (B, 64 if cell == "lstm" else 32) and logits.shape == (T, B, 11) and value.shape == (T, B)
    max_ent = 3 * math.log(3) + math.log(2)
    assert float(MultiCategorical(logits).entropy().mean()) > 0.99 * max_ent


def test_toy_obs_without_rays():
    net = RecurrentActorCritic(action_dims=(2,), hidden=8, num_rays=0)
    x = (jnp.zeros((3, 5, 2)), jnp.zeros((3, 5), bool))
    params = net.init(jax.random.key(0), net.initial_carry(5), x)
    _, logits, value = net.apply(params, net.initial_carry(5), x)
    assert logits.shape == (3, 5, 2) and value.shape == (3, 5)