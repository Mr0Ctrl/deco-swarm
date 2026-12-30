from pathlib import Path
import pytest

import jax
import jax.numpy as jnp
import numpy as np

from src.configs import ConfigError, deep_merge, from_dict, to_dict, compile_arena, load_all
from src.envs import CTFEnv
from src.sim.state import BLUE, CARRIED, RED, STRAY
from src.sim.raycast import RAY_FEATURES

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CFG = load_all(CONFIGS)
ARENA = compile_arena(CONFIGS / "maps" / "ctf_pillars.yaml", CFG.simulation.physics)
ENV = CTFEnv(CFG, ARENA)
N = ENV.num_agents
NOOP = jnp.zeros((N, 4), jnp.int32)


def random_actions(key):
    return jax.random.randint(key, (N, 4), 0, jnp.array(ENV.action_dims))


def env_with(override):
    """CTFEnv on ARENA with `override` deep-merged into the base config."""
    return CTFEnv(from_dict(deep_merge(to_dict(CFG), override)), ARENA)


def test_shapes():
    obs, state = ENV.reset(jax.random.key(0))
    assert obs.shape == (N, ENV.obs_size) == (N, 909)
    obs, state, reward, term, trunc, info = ENV.step(jax.random.key(1), state, NOOP)
    assert obs.shape == (N, ENV.obs_size) and reward.shape == (N,)
    assert term.shape == () and trunc.shape == ()


def test_obs_range_after_random_play():
    step = jax.jit(ENV.step)
    _, state = ENV.reset(jax.random.key(0))
    for k in jax.random.split(jax.random.key(1), 50):
        k1, k2 = jax.random.split(k)
        obs, state, *_ = step(k1, state, random_actions(k2))
    assert bool(jnp.all(jnp.isfinite(obs)))
    assert float(obs.min()) >= -1.0 - 1e-5 and float(obs.max()) <= 1.0 + 1e-5


def test_symmetric_start_gives_identical_obs():
    _, state = ENV.reset(jax.random.key(0))
    W, H = ARENA.size
    red_pos = ARENA.spawns[0, :2, :2]
    red_h = ARENA.spawns[0, :2, 2]
    blue_pos = jnp.stack([W - red_pos[:, 0], H - red_pos[:, 1]], axis=-1)     # rotate_180
    blue_h = jnp.mod(red_h + 180.0, 360.0)
    state = state._replace(pos=jnp.concatenate([red_pos, blue_pos]),
                           heading_deg=jnp.concatenate([red_h, blue_h]))
    obs = ENV.get_obs(state)
    np.testing.assert_allclose(obs[0], obs[2], atol=1e-4)     # red_0 vs blue_0
    np.testing.assert_allclose(obs[1], obs[3], atol=1e-4)


def test_time_limit_truncates_and_resets():
    _, state = ENV.reset(jax.random.key(0))
    state = state._replace(step=jnp.array(CFG.environment.episode.max_steps - 1),
                           score=jnp.array([2, 1]))
    _, new_state, reward, term, trunc, info = ENV.step(jax.random.key(1), state, NOOP)
    assert bool(trunc) and not bool(term)                      # B5: time limit -> truncated
    assert int(new_state.step) == 0 and new_state.score.tolist() == [0, 0]
    assert info["score"].tolist() == [2, 1]
    assert float(reward[0]) > 0 > float(reward[2])             # red won


def red_carrier_at_home_base(score):
    _, state = ENV.reset(jax.random.key(0))
    pos = state.pos.at[0].set(ARENA.base[0, :2] + jnp.array([0.5, 0.0]))   # red_0 in red base
    return state._replace(pos=pos, score=jnp.array(score),
                          flag_state=state.flag_state.at[BLUE].set(CARRIED),
                          flag_carrier=state.flag_carrier.at[BLUE].set(0))


def test_score_limit_terminates_and_resets():
    limit = CFG.environment.episode.score_limit
    state = red_carrier_at_home_base([limit - 1, 0])
    _, new_state, reward, term, trunc, info = ENV.step(jax.random.key(1), state, NOOP)
    assert bool(term) and not bool(trunc)                      # B4/B5: score limit -> terminated
    assert info["score"].tolist() == [limit, 0]
    assert new_state.score.tolist() == [0, 0] and int(new_state.step) == 0
    rw = CFG.environment.rewards
    np.testing.assert_allclose(reward[0], rw.capture_reward + rw.win_reward, rtol=1e-6)
    np.testing.assert_allclose(reward[2], -rw.capture_reward - rw.win_reward, rtol=1e-6)


def test_no_end_before_limits():
    _, state, _, term, trunc, _ = ENV.step(jax.random.key(1), red_carrier_at_home_base([0, 0]), NOOP)
    assert not bool(term) and not bool(trunc) and state.score.tolist() == [1, 0]


def test_capture_reward_is_zero_sum():
    state = red_carrier_at_home_base([0, 0])
    _, new_state, reward, term, _, info = ENV.step(jax.random.key(1), state, NOOP)
    assert info["score"].tolist() == [1, 0]
    assert bool(info["events"].captured[0])
    red, blue = reward[:N // 2], reward[N // 2:]
    assert bool(jnp.all(red > 0)) and bool(jnp.all(blue < 0))


def test_jit_vmap_many_envs():
    B = 64
    keys = jax.random.split(jax.random.key(0), B)
    obs, state = jax.vmap(ENV.reset)(keys)
    actions = jax.vmap(random_actions)(keys)
    obs, state, reward, term, trunc, info = jax.jit(jax.vmap(ENV.step))(keys, state, actions)
    assert obs.shape == (B, N, ENV.obs_size) and reward.shape == (B, N) and term.shape == (B,)


def test_prev_action_is_stored_and_observed():
    _, state = ENV.reset(jax.random.key(0))
    act = NOOP.at[0].set(jnp.array([1, 2, 1, 1]))                 # forward, right, left turn, fire
    obs, state, *_ = ENV.step(jax.random.key(1), state, act)
    assert state.prev_action[0].tolist() == [1, 2, 1, 1]
    np.testing.assert_allclose(obs[0, 900:904], [1.0, -1.0, 1.0, 1.0])  # self state starts with it
    np.testing.assert_allclose(obs[1, 900:904], [0.0, 0.0, 0.0, 0.0])


def test_self_state_fields():
    # main's ego scalars: [prev action (4), carrying, own flag home, enemy flag home, in own base, cooldown]
    _, state = ENV.reset(jax.random.key(0))
    pos = state.pos.at[0].set(ARENA.base[0, :2] + jnp.array([0.5, 0.0]))   # red_0 in red base
    state = state._replace(pos=pos,
                           flag_state=state.flag_state.at[BLUE].set(CARRIED).at[RED].set(STRAY),
                           flag_carrier=state.flag_carrier.at[BLUE].set(0),
                           tag_cooldown=state.tag_cooldown.at[0].set(CFG.agent.tagger.cooldown_s / 2))
    selfs = ENV.get_obs(state)[:, 904:909]                # self block = obs[900:909]
    np.testing.assert_allclose(selfs[0], [1.0, 0.0, 0.0, 1.0, 0.5])    # red_0
    np.testing.assert_allclose(selfs[2], [0.0, 0.0, 0.0, 0.0, 0.0])    # blue_0: own flag carried away


def test_wall_contact_costs_collision_penalty():
    _, state = ENV.reset(jax.random.key(0))
    state = state._replace(pos=state.pos.at[0].set(jnp.array([0.6, 30.0])),
                           heading_deg=state.heading_deg.at[0].set(180.0))  # facing the left wall
    act = NOOP.at[0, 0].set(1)                                    # forward, into the wall
    _, _, reward, _, _, info = ENV.step(jax.random.key(1), state, act)
    assert info["events"].collided.tolist() == [True, False, False, False]
    np.testing.assert_allclose(reward[0], CFG.environment.rewards.collision_penalty, rtol=1e-6)
    np.testing.assert_allclose(reward[1:], 0.0)


def test_opponents_invalid_value():
    with pytest.raises(ConfigError, match="opponents"):
        env_with({"environment": {"episode": {"opponents": "nobody"}}})


@pytest.mark.parametrize("laser", [False, True])
def test_no_opponents_blue_stays_dead(laser):
    env = env_with({"environment": {"episode": {"opponents": "none"}}, "agent": {"tagger": {"enabled": laser}}})
    n, r = env.num_agents, env.cfg.agent.perception.ray_count
    blue = np.asarray(env.team) == BLUE
    step = jax.jit(env.step)
    obs, state = env.reset(jax.random.key(0))
    key = jax.random.key(1)
    for _ in range(200):
        key, ka, ks = jax.random.split(key, 3)
        actions = jax.random.randint(ka, (n, 4), 0, jnp.array(env.action_dims))
        obs, state, *_ = step(ks, state, actions)
        assert not np.asarray(state.alive)[blue].any()
        rays = np.asarray(obs[:, : r * RAY_FEATURES]).reshape(n, r, RAY_FEATURES)
        assert rays[~blue, :, 3].max() == 0          # column 3 = solid hit is an enemy


def shaped_env(weight, gamma=0.99):
    return env_with({"environment": {"episode": {"opponents": "none", "team_size": 1},
                                     "rewards": {"progress_weight": weight}},
                     "train": {"ppo": {"gamma": gamma}}})


def shaping_of(action, gamma=0.99):
    """Shaping part of red_0's reward for one step from spawn, facing +x (toward the blue flag)."""
    on, off = shaped_env(1.0, gamma), shaped_env(0.0, gamma)
    _, state = on.reset(jax.random.key(0))
    state = state._replace(heading_deg=state.heading_deg.at[0].set(0.0))
    a = jnp.zeros((on.num_agents, 4), jnp.int32).at[0].set(jnp.array(action))
    k = jax.random.key(1)
    return float(on.step(k, state, a)[2][0] - off.step(k, state, a)[2][0])


def test_progress_sign():
    assert shaping_of([1, 0, 0, 0]) > 0              # forward = toward the flag
    assert shaping_of([2, 0, 0, 0]) < 0              # backward = away


def test_progress_telescopes_with_gamma_one():
    on, off = shaped_env(1.0, 1.0), shaped_env(0.0, 1.0)
    _, state = on.reset(jax.random.key(0))
    arena = on.arena_of(state)
    target = on._progress_target(state, arena)       # far from the flag: no pickup in 30 steps
    phi_start = on._potential(state.pos, target, arena)[0]
    total, key = 0.0, jax.random.key(1)
    for _ in range(30):
        key, ka, ks = jax.random.split(key, 3)
        a = jax.random.randint(ka, (on.num_agents, 4), 0, jnp.array(on.action_dims))
        _, new_state, r_on, *_ = on.step(ks, state, a)
        r_off = off.step(ks, state, a)[2]
        total += float(r_on[0] - r_off[0])
        state = new_state
    phi_end = on._potential(state.pos, target, arena)[0]
    np.testing.assert_allclose(total, phi_end - phi_start, atol=1e-4)


def test_random_flip_y():
    chiral = compile_arena(CONFIGS / "maps" / "stage1_single" / "s102_center_wall.yaml", CFG.simulation.physics)
    env = CTFEnv(CFG, chiral, random_flip_y=True)
    flips = [bool(env.reset(jax.random.key(i))[1].flipped) for i in range(16)]
    assert any(flips) and not all(flips)

    k_t = jax.random.key(flips.index(True))
    k_f = jax.random.key(flips.index(False))
    _, s_t = env.reset(k_t)
    _, s_f = env.reset(k_f)
    H = float(chiral.size[1])
    np.testing.assert_allclose(env.arena_of(s_f).segments[4], chiral.segments[4])
    np.testing.assert_allclose(env.arena_of(s_t).segments[4], [
        chiral.segments[4, 0], H - chiral.segments[4, 1],
        chiral.segments[4, 2], H - chiral.segments[4, 3],
    ])
    # forced map_id (eval/viewer) never flips
    _, s_eval = env.reset(k_t, map_id=0)
    assert not bool(s_eval.flipped)

