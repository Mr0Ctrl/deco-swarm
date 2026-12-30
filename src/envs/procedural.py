"""Procedural CTF maps generated inside the env in pure JAX: a new map at every reset, nothing stored.

The arena is a grid of `cell_m` cells. Walls are placed on interior cell edges, always in
rotate_180 pairs (edge e and its rotated twin), so every map is point-symmetric like the
hand-made ones (FTW rule). Corridors are one cell wide (cell_m >= the 2.5 m map rule).
Each team gets a wall-free 3 x 2 cell home block with the base, flag and spawns. With
`random_home` the red block is placed anywhere in the left half (blue: its rotated twin), so the
bases are not always at the same spot. Spawns are drawn in the half disc in front of the base
(facing the enemy half) at every reset; blue spawns are the rotated twins of the red ones.
A map is only accepted if the two bases are connected (cell flood fill); `tries` candidates
are drawn in parallel and the first connected one is used, else an open map (no walls).
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from src.configs import ConfigError
from src.configs.arena import Arena

PROCEDURAL = "procedural" # map name in a curriculum: a freshly generated map per episode


class ProcGen(NamedTuple):
    """Static tables of one grid layout (numpy at build time, constants inside jit).

    P = number of possible red home-block placements (1 without random_home).
    """
    edges: np.ndarray       # (E, 4) interior cell edges [x1, y1, x2, y2]
    twin: np.ndarray        # (E,) index of the rotate_180 twin edge
    sides: np.ndarray       # (E, 2) the two cells an edge separates (cell = row * C + col)
    choosable: np.ndarray   # (P, E) bool: canonical edge of its pair and outside both home blocks
    start_cell: np.ndarray  # (P,) a cell of the red home block
    goal_cell: np.ndarray   # (P,) its rotated twin in the blue home block
    base_xy: np.ndarray     # (P, 2) red base / flag stand (a corner inside the block)
    box: np.ndarray         # (P, 4) red home block [x0, y0, x1, y1]
    base_r: float           # base radius
    spawn_d: tuple          # (min, max) spawn distance from the base
    margin: float           # spawn clearance from the home block edges (walls may stand there)
    template: Arena         # border, default bases/flags/spawns, empty gates (shape placeholder)


def build_procgen(cfg, physics) -> ProcGen:
    """cfg: environment.procedural, physics: simulation.physics (padding sizes)."""
    W, H, s = cfg.width_m, cfg.height_m, cfg.cell_m
    C, R = int(round(W / s)), int(round(H / s))
    if abs(C * s - W) > 1e-6 or abs(R * s - H) > 1e-6:
        raise ConfigError(f"environment.procedural: width/height must be multiples of cell_m ({W}x{H}, {s})")
    if C < 6 or C % 2 or R < 4 or R % 2:
        raise ConfigError(f"environment.procedural: need an even grid of >= 6 x 4 cells, got {C} x {R}")
    if 2 * cfg.max_walls + 4 > physics.max_segments:
        raise ConfigError(f"environment.procedural.max_walls={cfg.max_walls}: 2 * max_walls + 4 border "
                          f"> simulation.physics.max_segments={physics.max_segments}")
    if not 0 <= cfg.min_walls <= cfg.max_walls:
        raise ConfigError("environment.procedural: need 0 <= min_walls <= max_walls")

    cell = lambda r, c: r * C + c
    edges, sides, key = [], [], {}
    for c in range(1, C): # vertical edge between (r, c-1) and (r, c)
        for r in range(R):
            key[("v", c, r)] = len(edges)
            edges.append([c * s, r * s, c * s, (r + 1) * s]); sides.append([cell(r, c - 1), cell(r, c)])
    for r in range(1, R): # horizontal edge between (r-1, c) and (r, c)
        for c in range(C):
            key[("h", r, c)] = len(edges)
            edges.append([c * s, r * s, (c + 1) * s, r * s]); sides.append([cell(r - 1, c), cell(r, c)])
    twin = np.zeros(len(edges), np.int32)
    for (kind, i, j), e in key.items(): # rotate_180: (x, y) -> (W - x, H - y)
        twin[e] = key[("v", C - i, R - 1 - j)] if kind == "v" else key[("h", R - i, C - 1 - j)]
    sides = np.asarray(sides, np.int32)

    canonical = np.arange(len(edges)) < twin
    if cfg.random_home: # red block cols c0..c0+2 stay in the left half, so the blocks never overlap
        placements = [(c0, r0) for c0 in range(C // 2 - 2) for r0 in range(R - 1)]
    else: # left middle (the original fixed layout)
        placements = [(0, R // 2 - 1)]
    choosable, start, goal, base_xy, box = [], [], [], [], []
    for c0, r0 in placements:
        red_home = {cell(r, c) for r in (r0, r0 + 1) for c in range(c0, c0 + 3)}
        home = red_home | {R * C - 1 - k for k in red_home} # + the blue twin block
        inside_home = np.array([a in home and b in home for a, b in sides])
        choosable.append(canonical & ~inside_home & ~inside_home[twin])
        start.append(cell(r0, c0)); goal.append(R * C - 1 - cell(r0, c0))
        base_xy.append(((c0 + 1) * s, (r0 + 1) * s)) # base 1 cell in from the block's back edge
        box.append((c0 * s, r0 * s, (c0 + 3) * s, (r0 + 2) * s))
    choosable, base_xy, box = np.asarray(choosable), np.asarray(base_xy, np.float32), np.asarray(box, np.float32)

    # template (default placement, heading 0 = facing the enemy half); real spawns are drawn per map
    bx, by, br = s, H / 2, min(3.0, 0.6 * s)
    margin = 1.0 # > body radius: a wall on the block edge never overlaps a spawn
    spawn_d = (br + 0.5, 2.0 * s - margin)
    red_spawns = [(2.0 * s, H / 2, 0.0), (2.5 * s, H / 2 - 0.6 * s, 0.0), (2.5 * s, H / 2 + 0.6 * s, 0.0),
                  (1.6 * s, H / 2 - 0.6 * s, 0.0), (1.6 * s, H / 2 + 0.6 * s, 0.0)]
    K, S, G = physics.max_team_size, physics.max_segments, physics.max_moving_walls
    spawns = np.zeros((2, K, 3), np.float32); spawn_mask = np.zeros((2, K), bool)
    for i, (x, y, h) in enumerate(red_spawns[:K]):
        spawns[0, i] = (x, y, h); spawns[1, i] = (W - x, H - y, (h + 180.0) % 360.0)
        spawn_mask[:, i] = True
    segs = np.zeros((S, 4), np.float32); seg_mask = np.zeros(S, bool)
    segs[:4] = [[0, 0, W, 0], [W, 0, W, H], [W, H, 0, H], [0, H, 0, 0]]; seg_mask[:4] = True
    template = Arena(
        segments=jnp.asarray(segs), segment_mask=jnp.asarray(seg_mask),
        size=jnp.asarray([W, H], jnp.float32),
        base=jnp.asarray([[bx, by, br], [W - bx, H - by, br]], jnp.float32),
        flag_stand=jnp.asarray([[bx, by], [W - bx, H - by]], jnp.float32),
        flag_radius=jnp.asarray(0.6, jnp.float32),
        spawns=jnp.asarray(spawns), spawn_mask=jnp.asarray(spawn_mask),
        gate_a=jnp.zeros((G, 4), jnp.float32), gate_b=jnp.zeros((G, 4), jnp.float32),
        gate_mask=jnp.zeros(G, bool), gate_speed=jnp.zeros(G, jnp.float32),
        gate_dwell=jnp.zeros(G, jnp.float32), gate_pair_id=jnp.arange(G, dtype=jnp.int32))
    return ProcGen(np.asarray(edges, np.float32), twin, sides, choosable,
                   np.asarray(start, np.int32), np.asarray(goal, np.int32), base_xy, box,
                   float(br), spawn_d, margin, template)


def _connected(walls, gen: ProcGen, num_cells: int, start, goal):
    """Flood fill over open cell edges from the red (start) to the blue (goal) home block."""
    a, b = jnp.asarray(gen.sides[:, 0]), jnp.asarray(gen.sides[:, 1])
    open_ = ~walls
    reach0 = jnp.zeros(num_cells, bool).at[start].set(True)

    def spread(_, reach):
        reach = reach.at[a].max(open_ & reach[b])
        return reach.at[b].max(open_ & reach[a])

    return jax.lax.fori_loop(0, num_cells, spread, reach0)[goal]


def _home(key, gen: ProcGen, p, W, H, num_spawns):
    """Bases, flag stands and spawns for home placement p.

    Red spawns: uniform angle in the half disc in front of the base (+x = towards the enemy half),
    distance in gen.spawn_d, clipped into the home block. Blue: the rotated twins (heading + 180).
    """
    bx, by = jnp.asarray(gen.base_xy)[p]
    x0, y0, x1, y1 = jnp.asarray(gen.box)[p]
    k_d, k_a = jax.random.split(key)
    d = jax.random.uniform(k_d, (num_spawns,), minval=gen.spawn_d[0], maxval=gen.spawn_d[1])
    ang = jax.random.uniform(k_a, (num_spawns,), minval=-jnp.pi / 2, maxval=jnp.pi / 2)
    m = gen.margin
    x = jnp.clip(bx + d * jnp.cos(ang), x0 + m, x1 - m)
    y = jnp.clip(by + d * jnp.sin(ang), y0 + m, y1 - m)
    red = jnp.stack([x, y, jnp.zeros_like(x)], -1)
    blue = jnp.stack([W - x, H - y, jnp.full_like(x, 180.0)], -1)
    base = jnp.asarray([[bx, by, gen.base_r], [W - bx, H - by, gen.base_r]], jnp.float32)
    return base, base[:, :2], jnp.stack([red, blue])


def generate_arena(key, gen: ProcGen, cfg) -> Arena:
    """A fresh rotate_180-symmetric map with connected bases. jit/vmap friendly."""
    E, S = len(gen.edges), gen.template.segments.shape[0]
    num_cells = int(gen.sides.max()) + 1
    twin = jnp.asarray(gen.twin)
    k_home, k_spawn, k_walls = jax.random.split(key, 3)
    p = jax.random.randint(k_home, (), 0, len(gen.base_xy)) # home placement of this map
    choosable = jnp.asarray(gen.choosable)[p]
    start, goal = jnp.asarray(gen.start_cell)[p], jnp.asarray(gen.goal_cell)[p]

    def candidate(k):
        k_n, k_u = jax.random.split(k)
        n = jax.random.randint(k_n, (), cfg.min_walls, cfg.max_walls + 1) # wall pairs on this map
        score = jnp.where(choosable, jax.random.uniform(k_u, (E,)), 2.0)
        rank = jnp.argsort(jnp.argsort(score))
        pick = choosable & (rank < n)
        walls = pick | pick[twin] # mirror every wall: point symmetry
        return walls, _connected(walls, gen, num_cells, start, goal)

    walls, ok = jax.vmap(candidate)(jax.random.split(k_walls, cfg.tries))
    first = jnp.argmax(ok)
    walls = jnp.where(ok.any(), walls[first], jnp.zeros(E, bool)) # fallback: open map

    order = jnp.argsort(~walls, stable=True)[: S - 4] # active walls first, padded with inactive
    mask = walls[order]
    segs = jnp.where(mask[:, None], jnp.asarray(gen.edges)[order], 0.0)
    t = gen.template
    W, H = t.size[0], t.size[1]
    base, flag_stand, spawns = _home(k_spawn, gen, p, W, H, t.spawns.shape[1])
    spawns = jnp.where(t.spawn_mask[:, :, None], spawns, 0.0)
    return t._replace(segments=t.segments.at[4:].set(segs), segment_mask=t.segment_mask.at[4:].set(mask),
                      base=base, flag_stand=flag_stand, spawns=spawns)
