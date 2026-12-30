"""Procedural maps (src/envs/procedural.py): symmetric, playable, a new one at every reset."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.configs import ConfigError, compile_arena, load_all
from src.envs import CTFEnv
from src.envs.procedural import PROCEDURAL, build_procgen, generate_arena
from src.training.curriculum import compile_maps, load_curriculum, procedural_ids
from tests.test_maps import reachable

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CFG = load_all(CONFIGS, experiment="f2_1v0_mlp")
PCFG, PHYS = CFG.environment.procedural, CFG.simulation.physics
GEN = build_procgen(PCFG, PHYS)
GEN_MANY = jax.jit(jax.vmap(lambda k: generate_arena(k, GEN, PCFG)))


def walls(arena):
    return np.asarray(arena.segments)[np.asarray(arena.segment_mask)]


def as_map(arena):
    """Arena -> the map dict layout tests/test_maps.reachable expects (border is added there)."""
    W, H = np.asarray(arena.size).tolist()
    return {"dimensions": {"width_m": W, "height_m": H},
            "walls": {"segments": [[s[:2].tolist(), s[2:].tolist()] for s in walls(arena)[4:]], "boxes": []}}


@pytest.mark.parametrize("seed", range(6))
def test_map_is_rotate_180_symmetric_and_bases_connected(seed):
    a = generate_arena(jax.random.key(seed), GEN, PCFG)
    W, H = np.asarray(a.size)
    segs = walls(a)
    rot = np.stack([W - segs[:, 0], H - segs[:, 1], W - segs[:, 2], H - segs[:, 3]], 1)   # rotated
    rev = rot[:, [2, 3, 0, 1]]                                                        # ... either direction
    close = (np.abs(segs[:, None] - rot[None]).max(-1) < 1e-4) | (np.abs(segs[:, None] - rev[None]).max(-1) < 1e-4)
    assert close.any(1).all()                                                         # every wall has its twin
    np.testing.assert_allclose(a.base[1, :2], [W - a.base[0, 0], H - a.base[0, 1]])
    m = as_map(a)
    sp = np.asarray(a.spawns)[np.asarray(a.spawn_mask)]
    for start in sp[:, :2]:                                                           # every spawn reaches both flags
        for flag in np.asarray(a.flag_stand):
            assert reachable(m, start, flag)


def test_wall_count_shapes_and_variety():
    many = GEN_MANY(jax.random.split(jax.random.key(0), 256))
    n = np.asarray(many.segment_mask).sum(1) - 4
    assert n.min() >= 2 * PCFG.min_walls and n.max() <= 2 * PCFG.max_walls
    fixed = compile_arena(CONFIGS / "maps" / "ctf_open.yaml", PHYS)
    one = jax.tree.map(lambda x: x[0], many)
    assert jax.tree.map(jnp.shape, one) == jax.tree.map(jnp.shape, fixed)             # stackable with real maps
    assert len({walls(jax.tree.map(lambda x: x[i], many)).tobytes() for i in range(32)}) == 32
    a1, a2 = (generate_arena(jax.random.key(5), GEN, PCFG) for _ in range(2))
    np.testing.assert_array_equal(a1.segments, a2.segments)                           # same key, same map


def test_bad_procedural_config_is_rejected():
    import dataclasses
    with pytest.raises(ConfigError, match="max_segments"):
        build_procgen(dataclasses.replace(PCFG, max_walls=40), PHYS)
    with pytest.raises(ConfigError, match="multiples"):
        build_procgen(dataclasses.replace(PCFG, width_m=62.0), PHYS)


def test_env_new_map_every_episode_and_fixed_within_it():
    fixed = compile_arena(CONFIGS / "maps" / "ctf_open.yaml", PHYS)
    env = CTFEnv(CFG, [fixed, GEN.template], map_probs=[0.0, 1.0], procedural_ids=(1,))
    step = jax.jit(env.step)
    obs, s = env.reset(jax.random.key(0))
    first = np.asarray(env.arena_of(s).segments)
    noop = jnp.ones((env.num_agents, 4), jnp.int32).at[:, 3].set(0)
    for k in range(5):                                                                # same match: same walls
        obs, s, *_ = step(jax.random.key(k + 1), s, noop)
        np.testing.assert_array_equal(env.arena_of(s).segments, first)
    s = s._replace(step=jnp.asarray(CFG.environment.episode.max_steps, jnp.int32))   # force the auto-reset
    _, s2, _, _, trunc, _ = step(jax.random.key(99), s, noop)
    assert bool(trunc) and not np.array_equal(np.asarray(env.arena_of(s2).segments), first)
    _, s_fixed = env.reset(jax.random.key(0), map_id=0)                              # forced fixed map is untouched
    np.testing.assert_array_equal(env.arena_of(s_fixed).segments, fixed.segments)


@pytest.mark.parametrize("name", ["nav_1v0_proc", "proc_finetune"])
def test_curriculum_with_procedural_compiles(name):
    curr = load_curriculum(CONFIGS / "curricula" / f"{name}.yaml")
    assert PROCEDURAL in curr.maps and PROCEDURAL not in curr.eval_maps
    arenas = compile_maps(curr, CONFIGS / "maps", PHYS, PCFG)
    env = CTFEnv(CFG, arenas, map_probs=curr.probs(len(curr.stages) - 1), procedural_ids=procedural_ids(curr))
    assert env.procedural_ids == (curr.maps.index(PROCEDURAL),)
    obs, _ = jax.jit(env.reset)(jax.random.key(0))
    assert obs.shape == (env.num_agents, env.obs_size)


def _point_segment_dist(p, segs):
    a, b = segs[:, :2], segs[:, 2:]
    t = np.clip(((p - a) * (b - a)).sum(-1) / np.maximum(((b - a) ** 2).sum(-1), 1e-9), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * (b - a)), axis=-1)


def test_home_varies_and_spawns_in_front_half_disc_clear_of_walls():
    many = GEN_MANY(jax.random.split(jax.random.key(1), 128))
    base = np.asarray(many.base)
    assert len({tuple(b) for b in base[:, 0, :2].round(3)}) >= 10                    # bases move between maps
    W, H = np.asarray(GEN.template.size)
    np.testing.assert_allclose(base[:, 1, :2], np.stack([W - base[:, 0, 0], H - base[:, 0, 1]], -1))
    lo, hi = GEN.spawn_d
    for i in range(128):
        a = jax.tree.map(lambda x: x[i], many)
        sp, mask = np.asarray(a.spawns), np.asarray(a.spawn_mask)
        red, blue = sp[0][mask[0]], sp[1][mask[1]]
        np.testing.assert_allclose(blue[:, :2], np.stack([W - red[:, 0], H - red[:, 1]], -1), atol=1e-4)
        rel = red[:, :2] - base[i, 0, :2]
        assert (rel[:, 0] >= -1e-4).all()                                              # front half (+x)
        assert (np.linalg.norm(rel, axis=-1) <= hi + 1e-4).all()
        assert (np.linalg.norm(rel, axis=-1) >= GEN.base_r).all()                     # outside the base
        assert (red[:, 0] < W / 2).all()                                               # own half
        for p in np.concatenate([red, blue])[:, :2]:
            assert _point_segment_dist(p, walls(a)).min() >= CFG.agent.body.radius_m   # no spawn inside a wall
    assert lo > GEN.base_r


def test_fixed_home_keeps_the_left_middle_layout():
    import dataclasses
    cfg = dataclasses.replace(PCFG, random_home=False)
    gen = build_procgen(cfg, PHYS)
    for seed in range(4):
        a = generate_arena(jax.random.key(seed), gen, cfg)
        np.testing.assert_allclose(a.base, GEN.template.base)


def test_random_spawn_heading_is_drawn_per_match_and_kept_for_respawn():
    import dataclasses
    fixed = compile_arena(CONFIGS / "maps" / "ctf_open.yaml", PHYS)
    ep = CFG.environment.episode
    def env_with(flag):
        cfg = dataclasses.replace(CFG, environment=dataclasses.replace(
            CFG.environment, episode=dataclasses.replace(ep, random_spawn_heading=flag)))
        return CTFEnv(cfg, fixed)
    on, off = env_with(True), env_with(False)
    heads = [float(on.reset(jax.random.key(k))[1].heading_deg[0]) for k in range(8)]
    assert len({round(h, 3) for h in heads}) == 8 and all(0.0 <= h < 360.0 for h in heads)
    _, s = on.reset(jax.random.key(3))
    sp = np.asarray(s.arena.spawns)
    assert np.isclose(sp[..., 2], float(s.heading_deg[0])).any()                     # respawn pose = start pose
    _, s_off = off.reset(jax.random.key(3))
    np.testing.assert_allclose(np.asarray(s_off.arena.spawns), np.asarray(fixed.spawns))
