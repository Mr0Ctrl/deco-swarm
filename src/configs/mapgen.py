"""Procedural CTF maps with dead ends (documents/map_curriculum.md, stage 4).

Every map is rotate_180 symmetric: structures are placed on Red's half and copied to Blue's half
by (x, y) -> (W - x, H - y); structures crossing the centre are self-symmetric.

Building blocks:
- pocket: U-shaped cul-de-sac (back wall + two side walls), width 3.5-6 m, depth 5-9 m
- trap:   a pocket on the straight line base -> enemy flag, opening towards the own base,
          so heading straight for the flag walks into the dead end
- wall:   a single straight barrier
- centre: a divider through the map centre, optionally with arms that form two pockets

Safety rules (checked for every candidate structure):
- at least CLEARANCE m between any two structures and between a structure and the border,
  so every passage is wider than the 2.5 m minimum and nothing is ever closed off:
  disjoint, open obstacles with agent-sized gaps cannot split the free space
- bases/flags and spawns stay clear of walls
compile_arena validates the result (symmetry, segment budget, bounds).
"""
import math

import numpy as np

CLEARANCE = 3.0          # m between structures, and to the border
BASE_CLEAR = 3.0         # m between a wall and a base circle
SPAWN_CLEAR = 2.5        # m between a wall and a spawn point
SIZES = ((50.0, 35.0), (60.0, 40.0), (64.0, 40.0), (70.0, 44.0))
BASE_R, FLAG_R = 2.5, 0.9


# ---- geometry ----
def _point_seg(p, a, b):
    ab, ap = b - a, p - a
    t = np.clip(np.dot(ap, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(ap - t * ab))


def _seg_seg(s, t):
    """Shortest distance between segments s = (a, b) and t = (c, d); 0 if they cross."""
    a, b = np.asarray(s[0]), np.asarray(s[1])
    c, d = np.asarray(t[0]), np.asarray(t[1])
    cross = lambda o, p, q: (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    d1, d2, d3, d4 = cross(c, d, a), cross(c, d, b), cross(a, b, c), cross(a, b, d)
    if (d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0):
        return 0.0
    return min(_point_seg(a, c, d), _point_seg(b, c, d), _point_seg(c, a, b), _point_seg(d, a, b))


def _dist(struct_a, struct_b):
    return min(_seg_seg(s, t) for s in struct_a for t in struct_b)


def _rot180(struct, W, H):
    return [((W - a[0], H - a[1]), (W - b[0], H - b[1])) for a, b in struct]


def _transform(local, cx, cy, angle_deg):
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    f = lambda p: (cx + c * p[0] - s * p[1], cy + s * p[0] + c * p[1])
    return [(f(a), f(b)) for a, b in local]


def _round(struct):
    r = lambda v: round(float(v), 2) + 0.0          # plain float, no -0.0
    return [((r(a[0]), r(a[1])), (r(b[0]), r(b[1]))) for a, b in struct]


# ---- building blocks ----
def pocket(cx, cy, width, depth, opening_deg):
    """U-shaped dead end centred at (cx, cy); its open side faces opening_deg."""
    w, d = width / 2, depth / 2
    local = [((-d, -w), (-d, w)),        # back wall
             ((-d, -w), (d, -w)),        # side walls, open at +x
             ((-d, w), (d, w))]
    return _transform(local, cx, cy, opening_deg)


def wall(cx, cy, length, angle_deg):
    return _transform([((-length / 2, 0.0), (length / 2, 0.0))], cx, cy, angle_deg)


def centre(W, H, length, arms=None):
    """Vertical divider through the centre; arms = (width, depth) adds two pockets (one per team)."""
    cx, cy = W / 2, H / 2
    segs = [((cx, cy - length / 2), (cx, cy + length / 2))]
    if arms:
        w, d = arms
        segs += [((cx - d, cy - w / 2), (cx + d, cy - w / 2)), ((cx - d, cy + w / 2), (cx + d, cy + w / 2))]
    return segs


# ---- one map ----
def _layout(rng, W, H):
    """Red base/flag position and 5 Red spawns (Blue is the rotated copy)."""
    if rng.random() < 0.5:
        base = np.array([6.0, H / 2])                          # centreline
    else:
        base = np.array([7.0, rng.choice([7.0, H - 7.0])])     # diagonal corners
    goal = np.array([W, H]) - base                             # Blue flag
    toward = math.degrees(math.atan2(*(goal - base)[::-1]))
    offsets = [(3.5, -3.5), (3.5, 3.5), (4.0, 0.0), (0.0, -4.0), (0.0, 4.0)]
    spawns = []
    for dx, dy in offsets:
        p = np.clip(base + (dx, dy), 2.0, (W - 2.0, H - 2.0))
        heading = (toward + rng.choice([-90, -45, 0, 0, 45, 90])) % 360
        spawns.append((float(p[0]), float(p[1]), float(heading)))
    return base, goal, spawns


def _ok(struct, placed, W, H, keep_out, spawns, half):
    for a, b in struct:
        for p in (a, b):
            if not (CLEARANCE <= p[0] <= W - CLEARANCE and CLEARANCE <= p[1] <= H - CLEARANCE):
                return False
            if half and p[0] > W / 2 - CLEARANCE / 2:          # twin must not touch it
                return False
    for centre_xy, r in keep_out:
        if min(_point_seg(np.asarray(centre_xy), np.asarray(a), np.asarray(b)) for a, b in struct) < r:
            return False
    for x, y, _ in spawns:
        if min(_point_seg(np.array([x, y]), np.asarray(a), np.asarray(b)) for a, b in struct) < SPAWN_CLEAR:
            return False
    return all(_dist(struct, other) >= CLEARANCE for other in placed)


def generate_map(seed: int, name: str, max_tries: int = 200) -> dict:
    """A random dead-end map as a map YAML dict (same layout as configs/maps/*.yaml)."""
    rng = np.random.default_rng(seed)
    W, H = SIZES[rng.integers(len(SIZES))]
    base, goal, spawns = _layout(rng, W, H)
    blue_spawns = [(W - x, H - y, (h + 180.0) % 360) for x, y, h in spawns]
    keep_out = [(base, BASE_R + BASE_CLEAR), (goal, BASE_R + BASE_CLEAR)]
    all_spawns = spawns + blue_spawns
    placed, pockets = [], 0

    def place(make, half=True):
        """Try random parameters until a structure fits; add it (and its twin) to the map."""
        nonlocal pockets
        for _ in range(max_tries):
            struct, is_pocket = make()
            struct = _round(struct)
            if not _ok(struct, placed, W, H, keep_out, all_spawns, half):
                continue
            twin = _rot180(struct, W, H) if half else None
            if twin is not None and not _ok(_round(twin), placed + [struct], W, H, keep_out, all_spawns, False):
                continue
            placed.append(struct)
            if twin is not None:
                placed.append(_round(twin))
            pockets += is_pocket * (2 if half else 1)
            return True
        return False

    # 1) optional centre divider, sometimes with arms (two centre pockets)
    if rng.random() < 0.5:
        arms = (rng.uniform(3.5, 6.0), rng.uniform(5.0, 9.0)) if rng.random() < 0.5 else None
        place(lambda: (centre(W, H, rng.uniform(0.3, 0.6) * H, arms), arms is not None), half=False)

    # 2) a trap on the straight line to the enemy flag, opening towards the own base
    def trap():
        t = rng.uniform(0.25, 0.42)
        p = base + t * (goal - base) + rng.normal(0.0, 1.0, 2)
        back = math.degrees(math.atan2(*(base - p)[::-1]))
        opening = round(back / 45.0) * 45.0
        return pocket(p[0], p[1], rng.uniform(3.5, 6.0), rng.uniform(5.0, 9.0), opening), True
    if rng.random() < 0.85:
        place(trap)

    # 3) more pockets and walls anywhere on Red's half
    def random_pocket():
        return pocket(rng.uniform(4, W / 2 - 4), rng.uniform(4, H - 4), rng.uniform(3.5, 6.0),
                      rng.uniform(5.0, 9.0), rng.choice(np.arange(0, 360, 45))), True
    def random_wall():
        return wall(rng.uniform(4, W / 2 - 4), rng.uniform(4, H - 4), rng.uniform(5.0, 12.0),
                    rng.choice([0, 45, 90, 135])), False
    for _ in range(rng.integers(1, 4)):
        place(random_pocket)
    for _ in range(rng.integers(0, 3)):
        place(random_wall)

    if pockets == 0:                       # every generated map must contain a dead end
        return generate_map(seed + 10_000, name, max_tries)

    segments = [[list(a), list(b)] for struct in placed for a, b in struct]
    r2 = lambda v: round(float(v), 2)
    return {
        "name": name,
        "symmetry": "rotate_180",
        "dimensions": {"width_m": float(W), "height_m": float(H)},
        "bases": {"red": [r2(base[0]), r2(base[1]), BASE_R], "blue": [r2(goal[0]), r2(goal[1]), BASE_R]},
        "flags": {"red": [r2(base[0]), r2(base[1])], "blue": [r2(goal[0]), r2(goal[1])], "radius_m": FLAG_R},
        "spawns": {"red": [[r2(x), r2(y), r2(h)] for x, y, h in spawns],
                   "blue": [[r2(x), r2(y), r2(h)] for x, y, h in blue_spawns]},
        "walls": {"segments": segments, "boxes": []},
    }


def min_structure_gap(map_dict) -> float:
    """Smallest distance between walls that are not connected (for tests). inf if < 2 walls."""
    segs = [tuple(map(tuple, s)) for s in map_dict["walls"]["segments"]]
    best = math.inf
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            d = _seg_seg(segs[i], segs[j])
            if d > 1e-6:                   # touching walls belong to the same structure
                best = min(best, d)
    return best
