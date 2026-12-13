"""Map curriculum: multi-map env, stage probabilities, advancing, per-map metrics, held-out eval."""
import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.configs import ConfigError, compile_arena, load_all
from src.envs import CTFEnv
from src.training.curriculum import (Curriculum, Stage, compile_maps, curriculum_from_dict, load_curriculum,
                                     make_evaluator, set_map_probs)
from src.training.ppo import make_train

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
MAPS = CONFIGS / "maps"
CFG = load_all(CONFIGS, experiment="f2_1v0_curriculum")
NAV = load_curriculum(CONFIGS / "curricula" / "nav_1v0.yaml")


def short_episodes(cfg, max_steps=8):
    ep = dataclasses.replace(cfg.environment.episode, max_steps=max_steps)
    return dataclasses.replace(cfg, environment=dataclasses.replace(cfg.environment, episode=ep))


def two_map_env(cfg=CFG, probs=None):
    maps = [compile_arena(MAPS / f"{m}.yaml", cfg.simulation.physics) for m in ("ctf_open", "ctf_pillars")]
    return CTFEnv(cfg, maps, map_probs=probs)


# ---- curriculum file ----
def test_nav_curriculum_loads_and_compiles():
    arenas = compile_maps(NAV, MAPS, CFG.simulation.physics)
    assert len(arenas) == len(NAV.maps) and NAV.eval_maps == (
        "stage1_single/s105_eval_diamond", "stage2_multi/s205_eval_scatter", "stage3_corridors/s305_eval_narow_lanes",
        "stage4_deadends/s405_eval_labyrinth", "stage4_deadends/s4_eval_center_trap")
    for k in range(len(NAV.stages)):
        p = NAV.probs(k)
        assert p.sum() == pytest.approx(1.0) and p[NAV.ids(NAV.eval_maps)].sum() == 0   # never train on eval
    assert curriculum_from_dict(NAV.to_dict()) == NAV


def test_probs_replay_earlier_stages():
    c = Curriculum((Stage("a", ("m0",)), Stage("b", ("m1", "m2"), ("e",))), replay=0.2)
    np.testing.assert_allclose(c.probs(0), [1.0, 0, 0, 0])
    np.testing.assert_allclose(c.probs(1), [0.2, 0.4, 0.4, 0.0])        # maps: m0, m1, m2, e


def test_eval_map_in_training_is_rejected():
    with pytest.raises(ConfigError):
        Curriculum((Stage("a", ("m0",), ("m1",)), Stage("b", ("m1",))))


def test_ready_to_advance():
    c = Curriculum((Stage("a", ("m0",), ("e",)), Stage("b", ("m1",))), advance_at=0.9, min_episodes=100)
    assert c.ready_to_advance(0, 0.95, 200, {"e": 0.92})
    assert not c.ready_to_advance(0, 0.85, 200, {"e": 0.92})            # train success too low
    assert not c.ready_to_advance(0, 0.95, 50, {"e": 0.92})             # too few episodes
    assert not c.ready_to_advance(0, 0.95, 200, {"e": 0.5})             # does not generalize yet
    assert not c.ready_to_advance(0, float("nan"), 200, {"e": 0.92})
    assert not c.ready_to_advance(1, 1.0, 1000, {})                     # last stage


def test_stage_time_limit():
    c = Curriculum((Stage("a", ("m0",), ("e",)), Stage("b", ("m1",))), max_chunks_per_stage=3)
    assert not c.ready_to_advance(0, 0.2, 200, {"e": 0.0}, chunks_in_stage=2)
    assert c.ready_to_advance(0, 0.2, 200, {"e": 0.0}, chunks_in_stage=3)    # gate not met, time is up
    assert not c.ready_to_advance(1, 0.2, 200, {}, chunks_in_stage=99)       # never past the last stage


# ---- multi-map env ----
def test_forced_map_matches_single_map_env():
    multi = two_map_env()
    single = CTFEnv(CFG, compile_arena(MAPS / "ctf_pillars.yaml", CFG.simulation.physics))
    key, actions = jax.random.key(3), jnp.ones((multi.num_agents, 4), jnp.int32)
    obs_m, st_m = multi.reset(key, map_id=1)
    obs_s, st_s = single.reset(key)
    np.testing.assert_array_equal(obs_m, obs_s)
    np.testing.assert_array_equal(multi.step(key, st_m, actions)[0], single.step(key, st_s, actions)[0])


def test_reset_draws_from_map_probs():
    env = two_map_env(probs=[0.0, 1.0])
    ids = jax.vmap(env.reset)(jax.random.split(jax.random.key(0), 64))[1].map_id
    assert np.all(np.asarray(ids) == 1)


def test_auto_reset_uses_state_probs():
    env = two_map_env(short_episodes(CFG, max_steps=1), probs=[1.0, 0.0])
    _, state = env.reset(jax.random.key(0))
    state = state._replace(map_probs=jnp.array([0.0, 1.0]))            # what set_map_probs does
    _, state, _, _, trunc, info = env.step(jax.random.key(1), state, jnp.zeros((env.num_agents, 4), jnp.int32))
    assert bool(trunc) and int(info["map_id"]) == 0 and int(state.map_id) == 1


# ---- training + eval plumbing ----
def tiny_trainer(env, updates=2):
    t = CFG.train
    ppo = dataclasses.replace(t.ppo, num_envs=8, num_steps=16, num_minibatches=2, total_timesteps=8 * 16 * updates)
    train = dataclasses.replace(t, ppo=ppo, model=dataclasses.replace(t.model, hidden=16),
                                log=dataclasses.replace(t.log, updates_per_chunk=updates))
    return make_train(train, env)


def test_per_map_metrics_and_set_map_probs():
    env = two_map_env(short_episodes(CFG), probs=[0.0, 1.0])
    tr = tiny_trainer(env)
    runner = tr.init(jax.random.key(0))
    runner, m = tr.train_chunk(runner)
    eps = np.asarray(m["map_episodes"]).sum(0)
    assert eps[0] == 0 and eps[1] == np.asarray(m["episodes"]).sum() > 0
    runner = set_map_probs(runner, [1.0, 0.0])                          # next stage: only map 0
    runner, _ = tr.train_chunk(runner)                                  # 8-step episodes: all envs reset
    runner, m = tr.train_chunk(runner)
    eps = np.asarray(m["map_episodes"]).sum(0)
    assert eps[1] == 0 and eps[0] > 0


def test_evaluator_shape_and_range():
    env = two_map_env(short_episodes(CFG, max_steps=5))
    tr = tiny_trainer(env)
    runner = tr.init(jax.random.key(0))
    rates = make_evaluator(env, tr.act_step, tr.initial_hstate, [0, 1], 4)(runner.train_state.params, jax.random.key(1))
    assert rates.shape == (2,) and np.all((np.asarray(rates) >= 0) & (np.asarray(rates) <= 1))


def test_evaluator_runs_gru():
    env = two_map_env(short_episodes(CFG, max_steps=5))
    t = CFG.train
    ppo = dataclasses.replace(t.ppo, num_envs=8, num_steps=16, num_minibatches=2, total_timesteps=8 * 16 * 2)
    tr = make_train(dataclasses.replace(t, ppo=ppo, model=dataclasses.replace(t.model, kind="gru", hidden=16)), env)
    runner = tr.init(jax.random.key(0))
    rates = make_evaluator(env, tr.act_step, tr.initial_hstate, [0, 1], 4)(runner.train_state.params, jax.random.key(1))
    assert rates.shape == (2,) and np.all(np.isfinite(np.asarray(rates)))
