"""Render top-down PNG previews of map YAML files and validate them via compile_arena."""

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pygame

from src.configs.arena import BLUE, RED, compile_arena
from src.configs.loader import load_all

BG_COLOR = (18, 22, 30)
HEADER_BG = (24, 30, 42)
GRID_COLOR = (32, 39, 54)
WALL_COLOR = (220, 226, 236)
TEXT_COLOR = (230, 235, 245)
RED_COLOR = (225, 75, 75)
BLUE_COLOR = (75, 145, 235)
RED_BASE_FILL = (110, 40, 45)
BLUE_BASE_FILL = (40, 75, 120)


def _world_to_px(x, y, W, H, margin_x, margin_y, header_h, scale):
    px = int(round(margin_x + x * scale))
    py = int(round(header_h + margin_y + (H - y) * scale))
    return px, py


def render_map_png(map_path: Path, out_path: Path, physics, agent_radius_m: float, width_px: int = 960) -> tuple[int, int, float, float]:
    """Compile and render one map YAML to a PNG file. Returns (num_segs, max_segs, W, H)."""
    arena = compile_arena(map_path, physics)
    W, H = float(arena.size[0]), float(arena.size[1])
    num_segs = int(np.asarray(arena.segment_mask).sum())
    max_segs = int(arena.segments.shape[0])

    header_h = 40
    pad = 36
    scale = (width_px - 2 * pad) / W
    height_px = header_h + int(round(H * scale)) + 2 * pad

    surf = pygame.Surface((width_px, height_px))
    surf.fill(BG_COLOR)
    pygame.draw.rect(surf, HEADER_BG, (0, 0, width_px, header_h))

    # 5 m reference grid inside arena bounds
    x0, y0 = _world_to_px(0.0, H, W, H, pad, pad, header_h, scale)
    x1, y1 = _world_to_px(W, 0.0, W, H, pad, pad, header_h, scale)
    for gx in range(0, int(W) + 1, 5):
        px, _ = _world_to_px(gx, 0.0, W, H, pad, pad, header_h, scale)
        pygame.draw.line(surf, GRID_COLOR, (px, y0), (px, y1), 1)
    for gy in range(0, int(H) + 1, 5):
        _, py = _world_to_px(0.0, gy, W, H, pad, pad, header_h, scale)
        pygame.draw.line(surf, GRID_COLOR, (x0, py), (x1, py), 1)

    # Bases
    base = np.asarray(arena.base)
    for team, fill, edge in ((RED, RED_BASE_FILL, RED_COLOR), (BLUE, BLUE_BASE_FILL, BLUE_COLOR)):
        bx, by, br = float(base[team, 0]), float(base[team, 1]), float(base[team, 2])
        cx, cy = _world_to_px(bx, by, W, H, pad, pad, header_h, scale)
        r_px = max(2, int(round(br * scale)))
        pygame.draw.circle(surf, fill, (cx, cy), r_px)
        pygame.draw.circle(surf, edge, (cx, cy), r_px, 2)

    # Walls (active segments only)
    segs = np.asarray(arena.segments)[np.asarray(arena.segment_mask)]
    for x_a, y_a, x_b, y_b in segs:
        p1 = _world_to_px(float(x_a), float(y_a), W, H, pad, pad, header_h, scale)
        p2 = _world_to_px(float(x_b), float(y_b), W, H, pad, pad, header_h, scale)
        pygame.draw.line(surf, WALL_COLOR, p1, p2, 3)

    # Moving gates (endpoint A in amber, endpoint B in cyan, thin slide tracks)
    g_mask = np.asarray(arena.gate_mask)
    if g_mask.any():
        g_a = np.asarray(arena.gate_a)[g_mask]
        g_b = np.asarray(arena.gate_b)[g_mask]
        for ga, gb in zip(g_a, g_b):
            a1 = _world_to_px(float(ga[0]), float(ga[1]), W, H, pad, pad, header_h, scale)
            a2 = _world_to_px(float(ga[2]), float(ga[3]), W, H, pad, pad, header_h, scale)
            b1 = _world_to_px(float(gb[0]), float(gb[1]), W, H, pad, pad, header_h, scale)
            b2 = _world_to_px(float(gb[2]), float(gb[3]), W, H, pad, pad, header_h, scale)
            pygame.draw.line(surf, (100, 110, 130), a1, b1, 1)
            pygame.draw.line(surf, (100, 110, 130), a2, b2, 1)
            pygame.draw.line(surf, (70, 210, 230), b1, b2, 2)
            pygame.draw.line(surf, (255, 190, 70), a1, a2, 3)

    # Flags
    flags = np.asarray(arena.flag_stand)
    flag_r = max(5, int(round(float(arena.flag_radius) * scale)))
    for team, color in ((RED, RED_COLOR), (BLUE, BLUE_COLOR)):
        fx, fy = _world_to_px(float(flags[team, 0]), float(flags[team, 1]), W, H, pad, pad, header_h, scale)
        pts = [(fx, fy - flag_r), (fx + flag_r, fy), (fx, fy + flag_r), (fx - flag_r, fy)]
        pygame.draw.polygon(surf, color, pts)
        pygame.draw.polygon(surf, TEXT_COLOR, pts, 1)

    # Spawns + heading arrows
    spawns = np.asarray(arena.spawns)
    spawn_mask = np.asarray(arena.spawn_mask)
    agent_r_px = max(4, int(round(agent_radius_m * scale)))
    for team, color in ((RED, RED_COLOR), (BLUE, BLUE_COLOR)):
        for i in range(spawns.shape[1]):
            if not spawn_mask[team, i]:
                continue
            sx, sy, hd = float(spawns[team, i, 0]), float(spawns[team, i, 1]), float(spawns[team, i, 2])
            cx, cy = _world_to_px(sx, sy, W, H, pad, pad, header_h, scale)
            pygame.draw.circle(surf, color, (cx, cy), agent_r_px, 2)
            rad = math.radians(hd)
            ex = cx + int(round(math.cos(rad) * (agent_r_px + 10)))
            ey = cy - int(round(math.sin(rad) * (agent_r_px + 10)))
            pygame.draw.line(surf, color, (cx, cy), (ex, ey), 2)

    # Header text
    font = pygame.font.SysFont("monospace", 16, bold=True)
    rel = map_path.relative_to(ROOT / "configs" / "maps") if (ROOT / "configs" / "maps") in map_path.parents else map_path.name
    label = f"{rel}  |  {W:.0f}x{H:.0f} m  |  segs {num_segs}/{max_segs}"
    surf.blit(font.render(label, True, TEXT_COLOR), (16, 11))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surf, str(out_path))
    return num_segs, max_segs, W, H


def parse_args(argv=None) -> argparse.Namespace:
    """Parse CLI arguments for map preview rendering."""
    parser = argparse.ArgumentParser(description="Validate and render map YAML previews to PNG.")
    parser.add_argument("--maps-dir", type=Path, default=ROOT / "configs" / "maps", help="Root directory containing map YAMLs")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "media" / "maps", help="Output directory for rendered PNGs")
    parser.add_argument("--width", type=int, default=960, help="Output image width in pixels")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    pygame.init()
    cfg = load_all(ROOT / "configs")
    map_files = sorted(args.maps_dir.rglob("*.yaml"))
    if not map_files:
        print(f"No map YAML files found under {args.maps_dir}")
        return 1

    failures = 0
    for mf in map_files:
        rel = mf.relative_to(args.maps_dir)
        out_png = args.out_dir / rel.with_suffix(".png")
        try:
            segs, max_segs, W, H = render_map_png(mf, out_png, cfg.simulation.physics, cfg.agent.body.radius_m, args.width)
            print(f"[OK]   {rel} -> {out_png.relative_to(ROOT)} ({W:.0f}x{H:.0f}m, segs {segs}/{max_segs})")
        except Exception as exc:
            failures += 1
            print(f"[FAIL] {rel}: {exc}")

    pygame.quit()
    print(f"\nRendered {len(map_files) - failures}/{len(map_files)} maps ({failures} failed).")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
