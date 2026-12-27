from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.configs import load_all
from src.models import ACTION_DIMS, ActorCritic, MultiCategorical, make_model, RecurrentActorCritic

MAX_ENTROPY = 3 * np.log(3) + np.log(2)   # uniform over (3, 3, 3, 2) ~ 3.989
OBS = 909
CFG = load_all(Path(__file__).resolve().parents[1] / "configs")


def test_uniform_entropy():
    dist = MultiCategorical(jnp.zeros((5, sum(ACTION_DIMS))))
    np.testing.assert_allclose(dist.entropy(), MAX_ENTROPY, rtol=1e-6)


def test_log_prob_is_sum_of_heads():
    logits = jax.random.normal(jax.random.key(0), (7, sum(ACTION_DIMS)))
    dist = MultiCategorical(logits)
    a = dist.sample(jax.random.key(1))
    manual, start = 0.0, 0
    for i, d in enumerate(ACTION_DIMS):
        lp = jax.nn.log_softmax(logits[:, start:start + d])
        manual = manual + lp[jnp.arange(7), a[:, i]]
        start += d
    np.testing.assert_allclose(dist.log_prob(a), manual, rtol=1e-6)


def test_samples_in_range():
    logits = jax.random.normal(jax.random.key(0), (1000, sum(ACTION_DIMS)))
    a = np.asarray(MultiCategorical(logits).sample(jax.random.key(1)))
    assert a.shape == (1000, 4)
    for i, d in enumerate(ACTION_DIMS):
        assert a[:, i].min() >= 0 and a[:, i].max() < d
        assert len(np.unique(a[:, i])) == d          # every value of every head shows up


def test_mode_is_argmax():
    logits = jnp.zeros(sum(ACTION_DIMS)).at[1].set(5.0).at[3 + 2].set(5.0).at[6].set(5.0).at[10].set(5.0)
    assert MultiCategorical(logits).mode().tolist() == [1, 2, 0, 1]


def test_actor_critic_shapes_and_initial_entropy():
    net = ActorCritic()
    obs = jax.random.normal(jax.random.key(0), (32, OBS))
    params = net.init(jax.random.key(1), obs)
    logits, value = jax.jit(net.apply)(params, obs)
    assert logits.shape == (32, sum(ACTION_DIMS)) and value.shape == (32,)
    ent = MultiCategorical(logits).entropy()
    assert float(ent.min()) > MAX_ENTROPY - 0.01   # scale 0.01 -> near-uniform policy at start


def test_make_model():
    assert isinstance(make_model(CFG.train.model), ActorCritic)
    assert isinstance(make_model(CFG.train.model.__class__(kind="gru", hidden=8)), RecurrentActorCritic)
    lstm = make_model(CFG.train.model.__class__(kind="lstm", hidden=8))
    assert isinstance(lstm, RecurrentActorCritic) and lstm.initial_carry(2).shape == (2, 16)
    with pytest.raises(ValueError, match="cnn_gru"):
        make_model(CFG.train.model.__class__(kind="cnn_gru", hidden=8))