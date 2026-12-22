from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from .loader import ConfigError
from .schema import PhysicsConfig

TOL = 1e-5
RED, BLUE = 0, 1
MAP_KEYS = {"name", "symmetry", "dimensions", "bases", "flags", "spawns", "walls"}
GATE_KEYS = {"a", "b", "speed_mps", "dwell_s"}

class Arena(NamedTuple):
    segments: jax.Array      # (max_segments, 4)  [x1, y1, x2, y2], padding rows = 0
    segment_mask: jax.Array  # (max_segments,)    bool
    size: jax.Array          # (2,)               [W, H]
    base: jax.Array          # (2, 3)             [team, (x, y, radius)]
    flag_stand: jax.Array    # (2, 2)             [team, (x, y)]
    flag_radius: jax.Array   # ()
    spawns: jax.Array        # (2, max_team_size, 3)  [team, i, (x, y, heading_deg)]
    spawn_mask: jax.Array    # (2, max_team_size) bool
    gate_a: jax.Array        # (max_moving_walls, 4)  endpoint A [x1, y1, x2, y2]
    gate_b: jax.Array        # (max_moving_walls, 4)  endpoint B [x1, y1, x2, y2]
    gate_mask: jax.Array     # (max_moving_walls,)    bool
    gate_speed: jax.Array    # (max_moving_walls,)    m/s
    gate_dwell: jax.Array    # (max_moving_walls,)    seconds paused at A / B
    gate_pair_id: jax.Array  # (max_moving_walls,)    symmetric twin group id

def _arr(value, shape, path):
    a = np.asarray(value, dtype=np.float32)
    if a.ndim != len(shape) or any(s is not None and s != d for s, d in zip(shape, a.shape)):
        raise ConfigError(f"{path}: expected shape {shape}, got {a.shape}")
    return a

def _wall_segments(W, H, walls):
    segs = [[0, 0, W, 0], [W, 0, W, H], [W, H, 0, H], [0, H, 0, 0]] # outer border
    for x, y, w, h in walls["boxes"]: # box -> 4 edges
        segs += [[x, y, x + w, y], [x + w, y, x + w, y + h],
                 [x + w, y + h, x, y + h], [x, y + h, x, y]]
    for (x1, y1), (x2, y2) in walls["segments"]:
        segs.append([x1, y1, x2, y2])
    return np.asarray(segs, dtype=np.float32).reshape(-1, 4)

def _rot_points(p, W, H): 
    return np.stack([W - p[..., 0], H - p[..., 1]], axis=-1)

def _same_set(a, b):
    if len(a) != len(b):
        return False
    if len(a) == 0:
        return True
    close = np.abs(a[:, None, :] - b[None, :, :]).max(-1) < TOL     # (len_a, len_b)
    return bool(close.any(1).all() and close.any(0).all())

def _mirror_x_points(p, W):
    return np.stack([W - p[..., 0], p[..., 1]], axis=-1)


def _check_symmetry(segs, base, flag, spawns, W, H, name, mode):
    if mode == "rotate_180":
        tf_pts = lambda p: _rot_points(p, W, H)
        tf_hdg = lambda h: (h + 180.0) % 360.0
    else:  # mirror_x
        tf_pts = lambda p: _mirror_x_points(p, W)
        tf_hdg = lambda h: (180.0 - h) % 360.0

    def fail(what):
        raise ConfigError(f"{name}: not {mode} symmetric ({what})")

    if not np.allclose(tf_pts(base[RED, :2]), base[BLUE, :2], atol=TOL) \
            or abs(base[RED, 2] - base[BLUE, 2]) > TOL:
        fail("bases")
    if not np.allclose(tf_pts(flag[RED]), flag[BLUE], atol=TOL):
        fail("flags")

    def pose_feats(s):
        h = np.deg2rad(s[:, 2])
        return np.concatenate([s[:, :2], np.cos(h)[:, None], np.sin(h)[:, None]], axis=1)
    red_tf = np.concatenate([tf_pts(spawns[RED][:, :2]), tf_hdg(spawns[RED][:, 2:])], axis=1)
    if not _same_set(pose_feats(red_tf), pose_feats(spawns[BLUE])):
        fail("spawns")

    tf_segs = np.concatenate([tf_pts(segs[:, :2]), tf_pts(segs[:, 2:])], axis=1)
    both = lambda s: np.concatenate([s, s[:, [2, 3, 0, 1]]])          # [a,b] == [b,a]
    if not _same_set(both(segs), both(tf_segs)):
        fail("walls")

def _seg_close(s1, s2):
    """True if segment s1 matches s2 in either endpoint order."""
    return (np.allclose(s1, s2, atol=TOL)
            or np.allclose(s1, s2[[2, 3, 0, 1]], atol=TOL))


def _compile_gates(raw_gates, W, H, name, physics: PhysicsConfig):
    """Parse and validate optional walls.moving_gates entries."""
    G = physics.max_moving_walls
    if not raw_gates:
        return (np.zeros((0, 4), np.float32), np.zeros((0, 4), np.float32),
                np.zeros(0, np.float32), np.zeros(0, np.float32))
    if not isinstance(raw_gates, list):
        raise ConfigError(f"{name}.walls.moving_gates: expected a list")
    if len(raw_gates) > G:
        raise ConfigError(f"{name}: {len(raw_gates)} moving_gates > max_moving_walls={G}")

    ga, gb, speed, dwell = [], [], [], []
    for i, g in enumerate(raw_gates):
        path = f"{name}.walls.moving_gates[{i}]"
        if not isinstance(g, dict) or set(g) != GATE_KEYS:
            raise ConfigError(f"{path}: keys must be {sorted(GATE_KEYS)}")
        a = _arr(g["a"], (2, 2), f"{path}.a").reshape(4)
        b = _arr(g["b"], (2, 2), f"{path}.b").reshape(4)
        sp = float(g["speed_mps"])
        dw = float(g["dwell_s"])
        if sp <= 0.0 or sp > physics.max_wall_speed_mps:
            raise ConfigError(f"{path}.speed_mps: must be in (0, {physics.max_wall_speed_mps}], got {sp}")
        if dw < 0.0:
            raise ConfigError(f"{path}.dwell_s: must be >= 0, got {dw}")
        pts = np.stack([a[:2], a[2:], b[:2], b[2:]])
        if (pts < 0).any() or (pts[:, 0] > W).any() or (pts[:, 1] > H).any():
            raise ConfigError(f"{path}: endpoint outside the map")
        ga.append(a); gb.append(b); speed.append(sp); dwell.append(dw)
    return (np.stack(ga), np.stack(gb),
            np.asarray(speed, np.float32), np.asarray(dwell, np.float32))


def _check_and_pair_gates(ga, gb, speed, dwell, W, H, name, mode):
    """Verify gate symmetry and assign identical pair_id to symmetric twins."""
    n = len(ga)
    if n == 0 or mode == "none":
        return np.arange(n, dtype=np.int32)
    tf_pts = (lambda p: _rot_points(p, W, H)) if mode == "rotate_180" else (lambda p: _mirror_x_points(p, W))
    tf_seg = lambda s: np.concatenate([tf_pts(s[:2]), tf_pts(s[2:])])

    pair_id = np.full(n, -1, dtype=np.int32)
    for i in range(n):
        ta, tb = tf_seg(ga[i]), tf_seg(gb[i])
        match = None
        for j in range(n):
            if (_seg_close(ta, ga[j]) and _seg_close(tb, gb[j])
                    and abs(speed[i] - speed[j]) <= TOL and abs(dwell[i] - dwell[j]) <= TOL):
                match = j
                break
        if match is None:
            raise ConfigError(f"{name}: not {mode} symmetric (moving_gates[{i}])")
        pair_id[i] = min(i, match)
    return pair_id


def compile_arena(path, physics: PhysicsConfig) -> Arena:
    path = Path(path)
    m = yaml.safe_load(path.read_text(encoding="utf-8"))
    name = path.stem
    if set(m) != MAP_KEYS:
        raise ConfigError(f"{name}: keys must be {sorted(MAP_KEYS)}, got {sorted(m)}")

    W, H = float(m["dimensions"]["width_m"]), float(m["dimensions"]["height_m"])
    segs = _wall_segments(W, H, m["walls"])
    ga, gb, g_speed, g_dwell = _compile_gates(m["walls"].get("moving_gates"), W, H, name, physics)
    base = np.stack([_arr(m["bases"][t], (3,), f"{name}.bases.{t}") for t in ("red", "blue")])
    flag = np.stack([_arr(m["flags"][t], (2,), f"{name}.flags.{t}") for t in ("red", "blue")])
    spawns = [_arr(m["spawns"][t], (None, 3), f"{name}.spawns.{t}") for t in ("red", "blue")]

    # --- validity ---
    if len(segs) > physics.max_segments:
        raise ConfigError(f"{name}: {len(segs)} segments > max_segments={physics.max_segments}")
    if len(spawns[RED]) != len(spawns[BLUE]):
        raise ConfigError(f"{name}: red/blue spawn counts differ")
    if len(spawns[RED]) > physics.max_team_size:
        raise ConfigError(f"{name}: {len(spawns[RED])} spawns > max_team_size={physics.max_team_size}")
    pts = np.concatenate([base[:, :2], flag, spawns[RED][:, :2], spawns[BLUE][:, :2]])
    if (pts < 0).any() or (pts[:, 0] > W).any() or (pts[:, 1] > H).any():
        raise ConfigError(f"{name}: base/flag/spawn outside the map")
    if m["symmetry"] in ("rotate_180", "mirror_x"):
        _check_symmetry(segs, base, flag, spawns, W, H, name, m["symmetry"])
    elif m["symmetry"] != "none":
        raise ConfigError(f"{name}: unknown symmetry {m['symmetry']!r}")
    g_pair = _check_and_pair_gates(ga, gb, g_speed, g_dwell, W, H, name, m["symmetry"])

    # --- pad to fixed shapes ---
    S, K, G = physics.max_segments, physics.max_team_size, physics.max_moving_walls
    seg_pad = np.zeros((S, 4), np.float32); seg_pad[: len(segs)] = segs
    seg_mask = np.zeros(S, bool);           seg_mask[: len(segs)] = True
    sp_pad = np.zeros((2, K, 3), np.float32)
    sp_mask = np.zeros((2, K), bool)
    for t in (RED, BLUE):
        sp_pad[t, : len(spawns[t])] = spawns[t]
        sp_mask[t, : len(spawns[t])] = True

    ga_pad = np.zeros((G, 4), np.float32);  ga_pad[: len(ga)] = ga
    gb_pad = np.zeros((G, 4), np.float32);  gb_pad[: len(gb)] = gb
    g_mask = np.zeros(G, bool);             g_mask[: len(ga)] = True
    g_sp_pad = np.zeros(G, np.float32);     g_sp_pad[: len(ga)] = g_speed
    g_dw_pad = np.zeros(G, np.float32);     g_dw_pad[: len(ga)] = g_dwell
    g_pid_pad = np.arange(G, dtype=np.int32); g_pid_pad[: len(ga)] = g_pair

    return Arena(
        segments=jnp.asarray(seg_pad),
        segment_mask=jnp.asarray(seg_mask),
        size=jnp.asarray([W, H], jnp.float32),
        base=jnp.asarray(base),
        flag_stand=jnp.asarray(flag),
        flag_radius=jnp.asarray(m["flags"]["radius_m"], jnp.float32),
        spawns=jnp.asarray(sp_pad),
        spawn_mask=jnp.asarray(sp_mask),
        gate_a=jnp.asarray(ga_pad),
        gate_b=jnp.asarray(gb_pad),
        gate_mask=jnp.asarray(g_mask),
        gate_speed=jnp.asarray(g_sp_pad),
        gate_dwell=jnp.asarray(g_dw_pad),
        gate_pair_id=jnp.asarray(g_pid_pad),
    )

def stack_arenas(arenas):
    return jax.tree.map(lambda *xs: jnp.stack(xs), *arenas)


def flip_arena_y(arena: Arena) -> Arena:
    """Reflect an Arena vertically (y -> H - y) to balance chiral maps at runtime."""
    H = arena.size[1]
    segs_flipped = arena.segments.at[:, 1].set(H - arena.segments[:, 1]).at[:, 3].set(H - arena.segments[:, 3])
    segs = jnp.where(arena.segment_mask[:, None], segs_flipped, 0.0)
    ga_flipped = arena.gate_a.at[:, 1].set(H - arena.gate_a[:, 1]).at[:, 3].set(H - arena.gate_a[:, 3])
    gb_flipped = arena.gate_b.at[:, 1].set(H - arena.gate_b[:, 1]).at[:, 3].set(H - arena.gate_b[:, 3])
    gate_a = jnp.where(arena.gate_mask[:, None], ga_flipped, 0.0)
    gate_b = jnp.where(arena.gate_mask[:, None], gb_flipped, 0.0)
    base = arena.base.at[:, 1].set(H - arena.base[:, 1])
    flag_stand = arena.flag_stand.at[:, 1].set(H - arena.flag_stand[:, 1])
    sp_flipped = arena.spawns.at[:, :, 1].set(H - arena.spawns[:, :, 1]).at[:, :, 2].set((-arena.spawns[:, :, 2]) % 360.0)
    spawns = jnp.where(arena.spawn_mask[:, :, None], sp_flipped, 0.0)
    return arena._replace(segments=segs, gate_a=gate_a, gate_b=gate_b,
                          base=base, flag_stand=flag_stand, spawns=spawns)