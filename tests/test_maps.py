"""Every map in configs/maps compiles and is playable; the dead-end generator is safe and reproducible."""
import re
from collections import deque
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.configs import compile_arena, load_all
from src.configs.mapgen import CLEARANCE, generate_map, min_structure_gap

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
MAPS = sorted((CONFIGS / "maps").rglob("*.yaml"))
GENERATED = sorted((CONFIGS / "maps" / "stage4_deadends").glob("s4_gen_*.yaml"))
CFG = load_all(CONFIGS)


def reachable(m, start, goal, radius=0.5, cell=0.25):
    """BFS on a grid of agent-centre positions that keep `radius` (+ margin) from every wall."""
    W, H = m["dimensions"]["width_m"], m["dimensions"]["height_m"]
    segs = [[0, 0, W, 0], [W, 0, W, H], [W, H, 0, H], [0, H, 0, 0]]
    segs += [[*a, *b] for a, b in m["walls"]["segments"]]
    for x, y, w, h in m["walls"]["boxes"]:
        segs += [[x, y, x + w, y], [x + w, y, x + w, y + h], [x + w, y + h, x, y + h], [x, y + h, x, y]]
    s = np.asarray(segs, float)
    xs, ys = np.arange(cell / 2, W, cell), np.arange(cell / 2, H, cell)
    p = np.stack(np.meshgrid(xs, ys, indexing="ij"), -1).reshape(-1, 2)            # (P, 2)
    a, ab = s[:, :2], s[:, 2:] - s[:, :2]
    t = np.clip(((p[:, None] - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1)
    d = np.linalg.norm(p[:, None] - (a + t[..., None] * ab), axis=-1).min(1)        # (P,)
    free = (d > radius + 0.05).reshape(len(xs), len(ys))
    idx = lambda q: (min(int(q[0] / cell), len(xs) - 1), min(int(q[1] / cell), len(ys) - 1))
    (si, sj), (gi, gj) = idx(start), idx(goal)
    seen, todo = {(si, sj)}, deque([(si, sj)])
    while todo:
        i, j = todo.popleft()
        if (i, j) == (gi, gj):
            return True
        for ni, nj in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= ni < len(xs) and 0 <= nj < len(ys) and free[ni, nj] and (ni, nj) not in seen:
                seen.add((ni, nj))
                todo.append((ni, nj))
    return False


@pytest.mark.parametrize("path", MAPS, ids=lambda p: str(p.relative_to(CONFIGS / "maps")))
def test_map_compiles_and_flags_are_reachable(path):
    compile_arena(path, CFG.simulation.physics)                        # symmetry, bounds, segment budget
    m = yaml.safe_load(path.read_text())
    for team, enemy in (("red", "blue"), ("blue", "red")):
        for x, y, _ in m["spawns"][team]:
            assert reachable(m, (x, y), m["flags"][enemy]), f"{team} spawn {(x, y)} can't reach the {enemy} flag"


def test_generator_is_deterministic():
    assert generate_map(5, "x") == generate_map(5, "x")
    assert generate_map(5, "x") != generate_map(6, "x")


@pytest.mark.parametrize("path", GENERATED, ids=lambda p: p.stem)
def test_generated_map_matches_its_seed_and_rules(path):
    text = path.read_text()
    seed = int(re.search(r"seed (\d+)", text.splitlines()[0]).group(1))
    m = yaml.safe_load(text)
    assert m == generate_map(seed, m["name"])                          # not edited by hand, reproducible
    assert min_structure_gap(m) >= CLEARANCE - 1e-6                    # every passage >= 3 m wide
