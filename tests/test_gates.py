"""Unit tests for sliding gates (moving walls): config, symmetry, dynamics, env, and flip_y."""
import dataclasses
import jax
import jax.numpy as jnp
import pytest
import yaml

from src.configs import ConfigError, compile_arena, load_all
from src.configs.arena import flip_arena_y
from src.envs import CTFEnv
from src.sim.gates import init_gates, step_gates


@pytest.fixture(scope="module")
def cfg():
    return load_all("configs")


def _write_map(tmp_path, name, moving_gates=None, symmetry="rotate_180"):
    data = {
        "name": name,
        "symmetry": symmetry,
        "dimensions": {"width_m": 60.0, "height_m": 40.0},
        "bases": {"red": [6.0, 20.0, 3.0], "blue": [54.0, 20.0, 3.0]},
        "flags": {"radius_m": 0.6, "red": [6.0, 20.0], "blue": [54.0, 20.0]},
        "spawns": {"red": [[10.0, 20.0, 0.0]], "blue": [[50.0, 20.0, 180.0]]},
        "walls": {"boxes": [], "segments": []},
    }
    if moving_gates is not None:
        data["walls"]["moving_gates"] = moving_gates
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def test_sample_map_compiles_and_pairs_twins(cfg):
    arena = compile_arena("configs/maps/stage5_dynamic/s501_twin_gates.yaml", cfg.simulation.physics)
    assert int(arena.gate_mask.sum()) == 2
    assert int(arena.gate_pair_id[0]) == int(arena.gate_pair_id[1])


def test_speed_limit_enforced(tmp_path, cfg):
    max_sp = cfg.simulation.physics.max_wall_speed_mps
    p = _write_map(tmp_path, "too_fast", moving_gates=[
        {"a": [[30.0, 10.0], [30.0, 16.0]], "b": [[30.0, 24.0], [30.0, 30.0]],
         "speed_mps": max_sp + 0.5, "dwell_s": 1.0},
    ])
    with pytest.raises(ConfigError, match="speed_mps"):
        compile_arena(p, cfg.simulation.physics)


def test_asymmetric_gate_rejected(tmp_path, cfg):
    p = _write_map(tmp_path, "asym_gate", moving_gates=[
        {"a": [[20.0, 10.0], [20.0, 16.0]], "b": [[20.0, 18.0], [20.0, 24.0]],
         "speed_mps": 2.0, "dwell_s": 1.0},
    ])
    with pytest.raises(ConfigError, match="symmetric"):
        compile_arena(p, cfg.simulation.physics)


def test_max_moving_walls_enforced(tmp_path, cfg):
    max_g = cfg.simulation.physics.max_moving_walls
    gates = [
        {"a": [[30.0, 5.0 + i], [30.0, 7.0 + i]], "b": [[30.0, 8.0 + i], [30.0, 10.0 + i]],
         "speed_mps": 1.0, "dwell_s": 1.0}
        for i in range(max_g + 1)
    ]
    p = _write_map(tmp_path, "too_many", moving_gates=gates, symmetry="none")
    with pytest.raises(ConfigError, match="max_moving_walls"):
        compile_arena(p, cfg.simulation.physics)


def test_symmetric_init_and_periodic_cycle(cfg):
    arena = compile_arena("configs/maps/stage5_dynamic/s501_twin_gates.yaml", cfg.simulation.physics)
    u, target, timer = init_gates(jax.random.key(42), arena)
    assert float(u[0]) == float(u[1])
    assert float(u[0]) in (0.0, 1.0)
    assert float(target[0]) == float(u[0])

    # Derive step counts from the map's own dwell, speed, and travel distance
    import math
    start = float(u[0])
    dt = 0.5
    d1 = float(jnp.linalg.norm(arena.gate_b[0, :2] - arena.gate_a[0, :2]))
    d2 = float(jnp.linalg.norm(arena.gate_b[0, 2:] - arena.gate_a[0, 2:]))
    travel = max(d1, d2)
    dwell_steps = math.ceil(float(arena.gate_dwell[0]) / dt) + 1
    slide_steps = math.ceil((travel / float(arena.gate_speed[0])) / dt)

    for _ in range(dwell_steps):
        u, target, timer = step_gates(u, target, timer, arena, dt)
    assert float(target[0]) == 1.0 - start
    assert float(u[0]) != start

    for _ in range(slide_steps):
        u, target, timer = step_gates(u, target, timer, arena, dt)
    assert float(u[0]) == pytest.approx(1.0 - start, abs=1e-5)
    assert float(u[1]) == pytest.approx(1.0 - start, abs=1e-5)


def test_flip_arena_y_reflects_gates(cfg):
    arena = compile_arena("configs/maps/stage5_dynamic/s501_twin_gates.yaml", cfg.simulation.physics)
    H = float(arena.size[1])
    flipped = flip_arena_y(arena)
    assert jnp.allclose(flipped.gate_a[0, 1], H - arena.gate_a[0, 1])
    assert jnp.allclose(flipped.gate_b[0, 3], H - arena.gate_b[0, 3])
    assert jnp.all(flipped.gate_pair_id == arena.gate_pair_id)


def test_ctf_env_mixed_static_and_dynamic_maps(cfg):
    static = compile_arena("configs/maps/ctf_open.yaml", cfg.simulation.physics)
    dynamic = compile_arena("configs/maps/stage5_dynamic/s501_twin_gates.yaml", cfg.simulation.physics)
    ep = dataclasses.replace(cfg.environment.episode, team_size=1, opponents="none")
    c = dataclasses.replace(cfg, environment=dataclasses.replace(cfg.environment, episode=ep))
    env = CTFEnv(c, [static, dynamic], random_flip_y=True)
    assert env.has_gates

    obs, state = jax.jit(lambda k: env.reset(k, map_id=1))(jax.random.key(0))
    assert obs.shape == (env.num_agents, env.obs_size)
    actions = jnp.zeros((env.num_agents, 4), jnp.int32)
    obs2, state2, _, _, _, _ = jax.jit(env.step)(jax.random.key(1), state, actions)
    assert obs2.shape == obs.shape
    assert jnp.all(jnp.isfinite(obs2))
    assert state2.gate_u.shape == (cfg.simulation.physics.max_moving_walls,)
