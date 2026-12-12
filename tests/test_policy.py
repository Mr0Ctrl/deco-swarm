"""2.8 watch mode: load a trained policy from a run folder and act with it."""
import dataclasses
from pathlib import Path

import jax
import numpy as np
import pytest

from src.configs import compile_arena, load_all
from src.envs import CTFEnv
from src.models import ACTION_DIMS
from src.training.checkpoint import CheckpointError, save_checkpoint
from src.training.policy import load_policy, load_run, make_act
from src.training.ppo import make_train

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def tiny_cfg():
    cfg = load_all(CONFIGS, experiment="f2_1v0_mlp")
    t = cfg.train
    ppo = dataclasses.replace(t.ppo, num_envs=4, num_steps=8, num_minibatches=2, total_timesteps=4 * 8 * 2)
    train = dataclasses.replace(t, ppo=ppo, model=dataclasses.replace(t.model, hidden=16),
                                log=dataclasses.replace(t.log, updates_per_chunk=1))
    return dataclasses.replace(cfg, train=train)


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory):
    """A run folder holding a checkpoint after one PPO update on CTF 1v0."""
    cfg = tiny_cfg()
    env = CTFEnv(cfg, compile_arena(CONFIGS / "maps" / "ctf_open.yaml", cfg.simulation.physics))
    tr = make_train(cfg.train, env)
    runner, _ = tr.train_chunk(tr.init(jax.random.key(0)))
    run = tmp_path_factory.mktemp("run")
    save_checkpoint(run / "ckpt", runner, update=1, env_steps=32, cfg=cfg,
                    extra={"exp": "f2_1v0_mlp", "map": "ctf_open", "seed": 0})
    return run, env, runner


def test_load_policy_restores_trained_params(trained_run):
    run, env, runner = trained_run
    pol = load_policy(run, env.obs_size)                 # run folder or run/ckpt both work
    assert pol.cfg == tiny_cfg() and pol.meta["map"] == "ctf_open"
    for a, b in zip(jax.tree.leaves(pol.params), jax.tree.leaves(runner.train_state.params)):
        np.testing.assert_array_equal(a, b)
    assert load_run(run / "ckpt")[0] == pol.cfg


def test_act_shapes_and_ranges(trained_run):
    run, env, _ = trained_run
    pol = load_policy(run, env.obs_size)
    obs, _ = env.reset(jax.random.key(1))
    for greedy in (False, True):
        action, value, probs = make_act(pol, greedy)(pol.params, obs, jax.random.key(2))
        assert action.shape == (env.num_agents, 4) and value.shape == (env.num_agents,)
        assert np.all(np.asarray(action) >= 0) and np.all(np.asarray(action) < np.array(ACTION_DIMS))
        for p, d in zip(probs, ACTION_DIMS):
            assert p.shape == (env.num_agents, d)
            np.testing.assert_allclose(np.asarray(p).sum(-1), 1.0, rtol=1e-5)
        if greedy:   # greedy = argmax of each head
            np.testing.assert_array_equal(action, np.stack([np.argmax(p, -1) for p in probs], -1))


def test_missing_run_raises(tmp_path):
    with pytest.raises(CheckpointError):
        load_policy(tmp_path, 909)
