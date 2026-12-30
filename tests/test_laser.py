"""Laser tagging, flag drop and respawn (scenarios ported from main's test_ctf_world)."""
import dataclasses
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.configs import ConfigError, compile_arena, load_all
from src.envs import CTFEnv
from src.sim.state import BLUE, CARRIED, HOME, STRAY

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CFG = load_all(CONFIGS)
PHYS = CFG.simulation.physics
OPEN = compile_arena(CONFIGS / "maps" / "ctf_open.yaml", PHYS)
PILLARS = compile_arena(CONFIGS / "maps" / "ctf_pillars.yaml", PHYS)
R = CFG.agent.body.radius_m
FAR = [[20.0, 5.0], [25.0, 5.0], [35.0, 35.0], [40.0, 35.0]]   # red_0, red_1, blue_0, blue_1


def laser_cfg(**tagger_changes):
    tagger = dataclasses.replace(CFG.agent.tagger, **{"enabled": True, **tagger_changes})
    return dataclasses.replace(CFG, agent=dataclasses.replace(CFG.agent, tagger=tagger))


ENV = CTFEnv(laser_cfg(), OPEN)
STEP = jax.jit(ENV.step)
NOOP = jnp.zeros((4, 4), jnp.int32)


def scene(env=ENV, heading=(0.0, 0.0, 180.0, 180.0), **where):
    """scene(a0=[x, y], ...) -> state with the given agents moved; the rest stay at FAR."""
    _, state = env.reset(jax.random.key(0))
    pos = [p[:] for p in FAR]
    for k, p in where.items():
        pos[int(k[1:])] = p
    return state._replace(pos=jnp.array(pos, jnp.float32), heading_deg=jnp.array(heading, jnp.float32))


def fire(*agents):
    a = NOOP
    for i in agents:
        a = a.at[i, 3].set(1)
    return a


def test_tag_removes_enemy_then_respawn_at_home_spawn():
    state = scene(a0=[20.0, 20.0], a2=[27.5, 20.0])
    _, state, _, _, _, info = STEP(jax.random.key(1), state, fire(0))
    ev = info["events"]
    assert bool(ev.tagged_enemy[0]) and bool(ev.got_tagged[2])
    assert not bool(ev.tagged_carrier[0])
    assert not bool(state.alive[2]) and float(state.respawn_timer[2]) > 0.0
    assert bool(state.beam_fired[0])
    np.testing.assert_allclose(state.beam_end[0], [27.5 - R, 20.0], atol=1e-4)

    dead_at = state.pos[2]
    _, state, *_ = STEP(jax.random.key(2), state, NOOP)
    np.testing.assert_allclose(state.pos[2], dead_at)                 # dead agents do not move
    assert not bool(state.beam_fired[0])                              # beams last one step

    ticks = CFG.environment.rules.respawn_s * PHYS.tick_hz
    for k in range(math.ceil(ticks / CFG.environment.episode.action_repeat)):
        _, state, *_ = STEP(jax.random.key(3 + k), state, NOOP)
    assert bool(state.alive[2])
    np.testing.assert_allclose(state.pos[2], ENV.home_pose[2, :2], atol=1e-4)
    # heading: this match's spawn heading (random with episode.random_spawn_heading)
    np.testing.assert_allclose(state.heading_deg[2], state.arena.spawns[BLUE, 0, 2], atol=1e-4)


def test_out_of_range_misses():
    rng = CFG.agent.tagger.range_m
    state = scene(a0=[20.0, 20.0], a2=[20.0 + rng + R + 0.5, 20.0])
    _, state, _, _, _, info = STEP(jax.random.key(1), state, fire(0))
    assert not bool(info["events"].got_tagged.any()) and bool(state.alive[2])
    assert bool(state.beam_fired[0])                                  # fired anyway -> cooldown
    assert float(state.tag_cooldown[0]) > 0.0
    np.testing.assert_allclose(state.beam_end[0], [20.0 + rng, 20.0], atol=1e-4)


def test_wall_blocks_the_beam():
    env = CTFEnv(laser_cfg(), PILLARS)                                 # wall x = 30, y in [16, 24]
    state = scene(env, a0=[25.0, 20.0], a2=[33.0, 20.0])
    _, state, _, _, _, info = jax.jit(env.step)(jax.random.key(1), state, fire(0))
    assert not bool(info["events"].got_tagged.any())
    np.testing.assert_allclose(state.beam_end[0], [30.0, 20.0], atol=1e-4)


def test_teammate_does_not_block():
    state = scene(a0=[20.0, 20.0], a1=[23.0, 20.0], a2=[27.0, 20.0])
    _, state, _, _, _, info = STEP(jax.random.key(1), state, fire(0))
    assert bool(info["events"].got_tagged[2]) and bool(state.alive[1])


def test_nearest_enemy_is_hit():
    state = scene(a0=[20.0, 20.0], a2=[28.0, 20.0], a3=[24.0, 20.0])
    _, state, _, _, _, info = STEP(jax.random.key(1), state, fire(0))
    assert info["events"].got_tagged.tolist() == [False, False, False, True]


def test_mutual_tag_in_the_same_tick():
    state = scene(a0=[20.0, 20.0], a2=[26.0, 20.0])                    # facing each other
    _, state, _, _, _, info = STEP(jax.random.key(1), state, fire(0, 2))
    assert info["events"].got_tagged.tolist() == [True, False, True, False]


def test_cooldown_blocks_the_next_shot():
    state = scene(a0=[20.0, 20.0], a2=[26.0, 20.0])
    _, state, *_ = STEP(jax.random.key(1), state, fire(0))
    state = state._replace(pos=state.pos.at[3].set(jnp.array([27.0, 20.0])))   # blue_1 steps in
    _, state, _, _, _, info = STEP(jax.random.key(2), state, fire(0))
    assert not bool(info["events"].got_tagged[3]) and not bool(state.beam_fired[0])


def test_tagged_carrier_drops_flag_and_owner_returns_it():
    state = scene(a0=[20.0, 20.0], a2=[26.0, 20.0])
    state = state._replace(flag_state=state.flag_state.at[BLUE].set(CARRIED),
                           flag_carrier=state.flag_carrier.at[BLUE].set(0))
    _, state, _, _, _, info = STEP(jax.random.key(1), state, fire(2))   # blue_0 tags the carrier
    assert bool(info["events"].tagged_carrier[2])
    assert int(state.flag_state[BLUE]) == STRAY and int(state.flag_carrier[BLUE]) == -1
    np.testing.assert_allclose(state.flag_pos[BLUE], [20.0, 20.0], atol=1e-4)

    state = state._replace(pos=state.pos.at[3].set(jnp.array([20.0, 20.5])))   # blue_1 touches it
    _, state, _, _, _, info = STEP(jax.random.key(2), state, NOOP)
    assert bool(info["events"].returned[3])
    assert int(state.flag_state[BLUE]) == HOME
    np.testing.assert_allclose(state.flag_pos[BLUE], OPEN.flag_stand[BLUE])


def test_carrier_cannot_fire_when_configured():
    env = CTFEnv(laser_cfg(carrier_can_fire=False), OPEN)
    state = scene(env, a0=[20.0, 20.0], a2=[26.0, 20.0])
    state = state._replace(flag_state=state.flag_state.at[BLUE].set(CARRIED),
                           flag_carrier=state.flag_carrier.at[BLUE].set(0))
    _, state, _, _, _, info = env.step(jax.random.key(1), state, fire(0))
    assert not bool(info["events"].got_tagged.any()) and float(state.tag_cooldown[0]) == 0.0


def test_laser_disabled_fire_is_a_no_op():
    env = CTFEnv(laser_cfg(enabled=False), OPEN)
    state = scene(env, a0=[20.0, 20.0], a2=[26.0, 20.0])
    _, state, _, _, _, info = env.step(jax.random.key(1), state, fire(0))
    assert bool(state.alive.all()) and not bool(state.beam_fired.any())
    assert float(state.tag_cooldown[0]) == 0.0 and not bool(info["events"].got_tagged.any())


def test_only_single_hit_tagging_is_supported():
    with pytest.raises(ConfigError, match="hits_to_tag"):
        CTFEnv(laser_cfg(hits_to_tag=2), OPEN)


def test_random_play_with_laser_stays_finite():
    keys = jax.random.split(jax.random.key(0), 32)
    obs, state = jax.vmap(ENV.reset)(keys)
    step = jax.jit(jax.vmap(ENV.step))
    dims = jnp.array(ENV.action_dims)
    for k in jax.random.split(jax.random.key(1), 100):
        k1, k2 = jax.random.split(k)
        actions = jax.random.randint(k1, (32, 4, 4), 0, dims)
        obs, state, reward, *_ = step(jax.random.split(k2, 32), state, actions)
    assert bool(jnp.all(jnp.isfinite(obs))) and bool(jnp.all(jnp.isfinite(reward)))


def test_tag_rewards():
    rw = CFG.environment.rewards
    state = scene(a0=[20.0, 20.0], a2=[26.0, 20.0])
    state = state._replace(flag_state=state.flag_state.at[BLUE].set(CARRIED),
                           flag_carrier=state.flag_carrier.at[BLUE].set(0))
    _, _, reward, *_ = STEP(jax.random.key(1), state, fire(2))           # blue_0 tags the carrier
    np.testing.assert_allclose(reward[2], rw.tag_reward + rw.carrier_tag_bonus, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(reward)[[0, 1, 3]], 0.0)      # being tagged costs nothing extra
