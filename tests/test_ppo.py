import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.configs import compile_arena, load_all
from src.envs import CTFEnv
from src.envs.toy import ReachTargetEnv
from src.training.gae import compute_gae
from src.training.ppo import make_train

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
BASE = load_all(CONFIGS)


def small_train_cfg(num_envs=8, num_steps=16, updates=2, hidden=32, lr=3.0e-4, minibatches=2):
    t = BASE.train
    ppo = dataclasses.replace(t.ppo, num_envs=num_envs, num_steps=num_steps, lr=lr,
                              num_minibatches=minibatches, total_timesteps=num_envs * num_steps * updates)
    return dataclasses.replace(t, ppo=ppo, model=dataclasses.replace(t.model, hidden=hidden),
                               log=dataclasses.replace(t.log, updates_per_chunk=updates))


def finite(metrics):
    return all(bool(jnp.all(jnp.isfinite(v))) for v in jax.tree.leaves(metrics))


# ---- 2.4.1 toy env ----
def test_toy_env_reach_target():
    env = ReachTargetEnv(size=8)
    _, s = env.reset(jax.random.key(0))
    s = s._replace(pos=jnp.array([3]), target=jnp.array([4]))
    _, new_s, reward, term, trunc, _ = env.step(jax.random.key(1), s, jnp.array([[1]]))   # step right
    assert bool(term) and not bool(trunc) and float(reward[0]) == 1.0
    assert int(new_s.step) == 0                                                         # auto-reset


def test_toy_env_jit_vmap():
    env = ReachTargetEnv()
    keys = jax.random.split(jax.random.key(0), 16)
    obs, s = jax.vmap(env.reset)(keys)
    obs, s, r, term, trunc, _ = jax.jit(jax.vmap(env.step))(keys, s, jnp.zeros((16, 1, 1), jnp.int32))
    assert obs.shape == (16, 1, 2) and r.shape == (16, 1) and term.shape == (16,)


# ---- 2.4.2 rollout ----
def test_rollout_shapes():
    tr = make_train(small_train_cfg(), ReachTargetEnv())
    runner, traj, _ = jax.jit(tr.rollout)(tr.init(jax.random.key(0)))
    T, B = 16, 8
    assert traj.obs.shape == (T, B, 2) and traj.action.shape == (T, B, 1)
    for x in (traj.log_prob, traj.value, traj.reward, traj.done, traj.valid):
        assert x.shape == (T, B)
    assert runner.last_obs.shape == (8, 1, 2)


# ---- 2.4.3 GAE wiring ----
def test_advantage_does_not_leak_across_episodes():
    tr = make_train(small_train_cfg(num_steps=64), ReachTargetEnv())
    runner, traj, _ = jax.jit(tr.rollout)(tr.init(jax.random.key(0)))
    last_value = jnp.zeros(traj.value.shape[1])
    adv, _ = compute_gae(traj.reward, traj.value, traj.done, last_value, 0.99, 0.95)
    d = np.asarray(traj.done)
    assert d.any()                                           # the rollout crosses episode ends
    # at a done step nothing from the next episode flows back: A_t = r_t - V_t
    np.testing.assert_allclose(np.asarray(adv)[d], np.asarray(traj.reward - traj.value)[d], rtol=1e-5, atol=1e-6)


# ---- 2.4.4 loss ----
def _batch_and_targets(tr, runner):
    runner, traj, _ = jax.jit(tr.rollout)(runner)
    adv, targets = compute_gae(traj.reward, traj.value, traj.done, jnp.zeros(traj.value.shape[1]), 0.99, 0.95)
    flat = lambda x: x.reshape((-1,) + x.shape[2:])
    return jax.tree.map(flat, traj), flat(adv), flat(targets)


def test_loss_at_rollout_params_has_ratio_one():
    tr = make_train(small_train_cfg(), ReachTargetEnv())
    runner = tr.init(jax.random.key(0))
    batch, adv, targets = _batch_and_targets(tr, runner)
    _, m = tr.loss_fn(runner.train_state.params, batch, adv, targets)
    assert abs(float(m["approx_kl"])) < 1e-6 and float(m["clip_frac"]) == 0.0


def test_invalid_rows_do_not_affect_loss_or_grads():
    tr = make_train(small_train_cfg(), ReachTargetEnv())
    runner = tr.init(jax.random.key(0))
    batch, adv, targets = _batch_and_targets(tr, runner)
    invalid = jnp.arange(batch.valid.shape[0]) % 2 == 1
    batch = batch._replace(valid=~invalid)
    noise = lambda x: jnp.where(invalid.reshape((-1,) + (1,) * (x.ndim - 1)), x * 0 + 7, x)
    mutated = batch._replace(obs=noise(batch.obs), log_prob=noise(batch.log_prob),
                             value=noise(batch.value), action=jnp.where(invalid[:, None], 0, batch.action))
    adv2, targets2 = noise(adv), noise(targets)
    params = runner.train_state.params
    g = jax.grad(lambda p, *a: tr.loss_fn(p, *a)[0])
    l1, l2 = tr.loss_fn(params, batch, adv, targets)[0], tr.loss_fn(params, mutated, adv2, targets2)[0]
    np.testing.assert_allclose(l1, l2, rtol=1e-6)
    for a, b in zip(jax.tree.leaves(g(params, batch, adv, targets)), jax.tree.leaves(g(params, mutated, adv2, targets2))):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-7)


# ---- 2.4.5 / 2.4.6 update + determinism ----
def test_train_chunk_runs_and_is_finite():
    tr = make_train(small_train_cfg(), ReachTargetEnv())
    runner, metrics = tr.train_chunk(tr.init(jax.random.key(0)))
    assert metrics["loss/total"].shape == (2,) and finite(metrics)


def test_same_key_same_params():
    tr = make_train(small_train_cfg(), ReachTargetEnv())
    p1 = tr.train_chunk(tr.init(jax.random.key(3)))[0].train_state.params
    p2 = tr.train_chunk(tr.init(jax.random.key(3)))[0].train_state.params
    for a, b in zip(jax.tree.leaves(p1), jax.tree.leaves(p2)):
        np.testing.assert_array_equal(a, b)


# ---- 2.4.7 learning on the toy task ----
def test_learns_toy_task():
    tr = make_train(small_train_cfg(num_envs=64, num_steps=32, updates=20, hidden=64, lr=1.0e-3, minibatches=4),
                    ReachTargetEnv())
    _, m = tr.train_chunk(tr.init(jax.random.key(0)))
    ret, success = np.asarray(m["return"]), np.asarray(m["success_rate"])
    assert ret[-1] > ret[0] + 0.2, (ret[0], ret[-1])
    assert success[-1] >= 0.98, success[-1]


# ---- 2.4.8 CTF smoke test ----
def test_ctf_1v0_smoke():
    cfg = load_all(CONFIGS, experiment="f2_1v0_mlp")
    arena = compile_arena(CONFIGS / "maps" / "ctf_open.yaml", cfg.simulation.physics)
    tr = make_train(small_train_cfg(), CTFEnv(cfg, arena))
    runner = tr.init(jax.random.key(0))
    _, traj, _ = jax.jit(tr.rollout)(runner)
    valid = np.asarray(traj.valid).reshape(16, 8, 2)        # (T, E, N): red_0, blue_0
    assert valid[..., 0].all() and not valid[..., 1].any()  # passive Blue never in the loss
    _, metrics = tr.train_chunk(runner)
    assert finite(metrics)


# ---- 2.7.3 / 2.7.4 recurrent PPO (GRU) ----
def gru_cfg(kind="gru", **kw):
    cfg = small_train_cfg(**kw)
    return dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, kind=kind))


def test_gru_rollout_carries_memory_and_reset_flags():
    tr = make_train(gru_cfg(num_steps=64), ReachTargetEnv())
    runner0 = tr.init(jax.random.key(0))
    runner, traj, _ = jax.jit(tr.rollout)(runner0)
    assert runner.hstate.shape == (8, 32) and traj.reset.shape == (64, 8)
    # reset[t] is the done of the step before: obs[t] is the first frame of a new episode
    np.testing.assert_array_equal(traj.reset[1:], traj.done[:-1])
    np.testing.assert_array_equal(traj.reset[0], runner0.last_done)
    np.testing.assert_array_equal(runner.last_done, traj.done[-1])


@pytest.mark.parametrize("kind", ["gru", "lstm"])
def test_gru_loss_at_rollout_params_has_ratio_one(kind):
    """Re-running whole sequences from init_hstate reproduces the step-by-step rollout exactly."""
    tr = make_train(gru_cfg(kind, num_steps=64), ReachTargetEnv())
    runner = tr.init(jax.random.key(0))
    runner = jax.jit(tr.rollout)(runner)[0]                  # start from a non-zero memory
    h0 = runner.hstate
    _, traj, _ = jax.jit(tr.rollout)(runner)
    assert traj.reset.any()                                  # the sequences cross episode ends
    adv, targets = compute_gae(traj.reward, traj.value, traj.done, jnp.zeros(8), 0.99, 0.95)
    _, m = tr.loss_fn(runner.train_state.params, traj, adv, targets, h0)
    assert abs(float(m["approx_kl"])) < 1e-6 and float(m["clip_frac"]) == 0.0


def test_gru_same_key_same_params():
    tr = make_train(gru_cfg(), ReachTargetEnv())
    p1 = tr.train_chunk(tr.init(jax.random.key(3)))[0].train_state.params
    p2 = tr.train_chunk(tr.init(jax.random.key(3)))[0].train_state.params
    for a, b in zip(jax.tree.leaves(p1), jax.tree.leaves(p2)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("kind", ["gru", "lstm"])
def test_gru_learns_task_that_needs_memory(kind):
    """Target shown only on the first step: the GRU/LSTM must remember it, the MLP can't."""
    kw = dict(num_envs=64, num_steps=32, updates=40, hidden=64, lr=1.0e-3, minibatches=4)
    env = ReachTargetEnv(hide_target=True)
    gru, mlp = make_train(gru_cfg(kind, **kw), env), make_train(small_train_cfg(**kw), env)
    _, m_gru = gru.train_chunk(gru.init(jax.random.key(0)))
    _, m_mlp = mlp.train_chunk(mlp.init(jax.random.key(0)))
    s_gru, s_mlp = np.asarray(m_gru["success_rate"])[-5:].mean(), np.asarray(m_mlp["success_rate"])[-5:].mean()
    assert s_gru >= 0.95 and s_gru > s_mlp + 0.1, (s_gru, s_mlp)


@pytest.mark.parametrize("kind, width", [("gru", 32), ("lstm", 64)])
def test_ctf_1v0_gru_smoke(kind, width):
    cfg = load_all(CONFIGS, experiment="f2_1v0_mlp")
    arena = compile_arena(CONFIGS / "maps" / "ctf_open.yaml", cfg.simulation.physics)
    tr = make_train(gru_cfg(kind), CTFEnv(cfg, arena))
    runner, metrics = tr.train_chunk(tr.init(jax.random.key(0)))
    assert runner.hstate.shape == (16, width) and finite(metrics)


def test_num_updates_is_whole_chunks():
    """train.py runs whole chunks; the lr schedule must cover all of them (no updates at lr = 0)."""
    cfg = small_train_cfg(updates=10)                              # 10 updates of 8 x 16 steps
    cfg = dataclasses.replace(cfg, log=dataclasses.replace(cfg.log, updates_per_chunk=4))
    assert make_train(cfg, ReachTargetEnv()).num_updates == 12     # 3 chunks x 4
