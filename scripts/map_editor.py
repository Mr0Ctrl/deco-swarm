"""Interactive 2D symmetric map editor for DECO-SWARM (auto-mirrors rotate_180).

Usage:
  venv/bin/python scripts/map_editor.py --map configs/maps/stage1_single/s1_diag_monolith.yaml
  venv/bin/python scripts/map_editor.py --new configs/maps/custom_map.yaml --size 60 40
"""

import argparse
import copy
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pygame
import yaml

from src.configs.arena import compile_arena
from src.configs.loader import load_all

BG_COLOR = (18, 22, 30)
HUD_BG = (24, 30, 42)
GRID_COLOR = (34, 42, 58)
GRID_MAJOR = (48, 58, 80)
WALL_COLOR = (230, 235, 245)
PREVIEW_COLOR = (120, 210, 160)
TEXT_COLOR = (230, 235, 245)
WARN_COLOR = (245, 100, 90)
OK_COLOR = (110, 220, 140)
RED_COLOR = (225, 75, 75)
BLUE_COLOR = (75, 145, 235)
RED_BASE_FILL = (110, 40, 45)
BLUE_BASE_FILL = (40, 75, 120)

TOL = 1e-3


def _r(v: float) -> float:
    return round(float(v), 2)


def _rot_pt(p, W, H):
    return [_r(W - p[0]), _r(H - p[1])]


def _rot_box(b, W, H):
    x, y, w, h = b
    return [_r(W - x - w), _r(H - y - h), _r(w), _r(h)]


def _rot_seg(s, W, H):
    return [_rot_pt(s[0], W, H), _rot_pt(s[1], W, H)]


def _same_pt(a, b):
    return abs(a[0] - b[0]) < TOL and abs(a[1] - b[1]) < TOL


def _same_seg(s1, s2):
    return (_same_pt(s1[0], s2[0]) and _same_pt(s1[1], s2[1])) or (
        _same_pt(s1[0], s2[1]) and _same_pt(s1[1], s2[0])
    )


def _same_box(b1, b2):
    return all(abs(a - b) < TOL for a, b in zip(b1, b2))


def _dist_pt_seg(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 == 0:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _fmt_list(vals):
    return "[" + ", ".join(f"{float(v):.1f}" if float(v).is_integer() else f"{float(v):g}" for v in vals) + "]"


def save_map_yaml(path: Path, data: dict) -> None:
    W = float(data["dimensions"]["width_m"])
    H = float(data["dimensions"]["height_m"])
    lines = [
        f"name: {data['name']}",
        f"symmetry: {data['symmetry']}       # (x, y, h) -> (W - x, H - y, h + 180)",
        "dimensions:",
        f"  width_m: {W}",
        f"  height_m: {H}",
        "",
        "bases:                     # [x, y, radius_m]",
        f"  red: {_fmt_list(data['bases']['red'])}",
        f"  blue: {_fmt_list(data['bases']['blue'])}",
        "",
        "flags:",
        f"  red: {_fmt_list(data['flags']['red'])}",
        f"  blue: {_fmt_list(data['flags']['blue'])}",
        f"  radius_m: {float(data['flags']['radius_m'])}",
        "",
        "spawns:                    # [x, y, heading_deg]",
        "  red:",
    ]
    for s in data["spawns"]["red"]:
        lines.append(f"    - {_fmt_list(s)}")
    lines.append("  blue:")
    for s in data["spawns"]["blue"]:
        lines.append(f"    - {_fmt_list(s)}")
    lines.append("")
    lines.append("walls:")
    if data["walls"]["segments"]:
        lines.append("  segments:")
        for a, b in data["walls"]["segments"]:
            lines.append(f"    - [{_fmt_list(a)}, {_fmt_list(b)}]")
    else:
        lines.append("  segments: []")
    if data["walls"]["boxes"]:
        lines.append("  boxes:                   # [x, y, w, h]")
        for box in data["walls"]["boxes"]:
            lines.append(f"    - {_fmt_list(box)}")
    else:
        lines.append("  boxes: []")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def default_map(name: str, W: float, H: float) -> dict:
    return {
        "name": name,
        "symmetry": "rotate_180",
        "dimensions": {"width_m": W, "height_m": H},
        "bases": {"red": [6.0, H / 2.0, 2.5], "blue": [W - 6.0, H / 2.0, 2.5]},
        "flags": {"red": [6.0, H / 2.0], "blue": [W - 6.0, H / 2.0], "radius_m": 0.9},
        "spawns": {"red": [[9.0, H / 2.0, 0.0]], "blue": [[W - 9.0, H / 2.0, 180.0]]},
        "walls": {"segments": [], "boxes": []},
    }


def segment_count(data: dict) -> int:
    return 4 + len(data["walls"]["segments"]) + 4 * len(data["walls"]["boxes"])


class MapEditor:
    TOOLS = ("segment", "box", "spawn", "base", "flag", "erase")

    def __init__(self, map_path: Path, data: dict, physics, agent_radius: float):
        self.map_path = map_path
        self.data = data
        self.physics = physics
        self.agent_radius = agent_radius
        self.undo_stack = []
        self.tool_idx = 0
        self.snap_step = 0.5
        self.snap_enabled = True
        self.drag_start = None
        self.status_msg = "Ready. Draw on one side; rotate_180 twin mirrors automatically."
        self.status_ok = True

        self.win_w = 1120
        self.win_h = 760
        self.header_h = 44
        self.footer_h = 34
        self.pad = 36

    @property
    def W(self) -> float:
        return float(self.data["dimensions"]["width_m"])

    @property
    def H(self) -> float:
        return float(self.data["dimensions"]["height_m"])

    def _layout(self):
        avail_w = self.win_w - 2 * self.pad
        avail_h = self.win_h - self.header_h - self.footer_h - 2 * self.pad
        scale = min(avail_w / self.W, avail_h / self.H)
        ox = (self.win_w - self.W * scale) / 2.0
        oy = self.header_h + (self.win_h - self.header_h - self.footer_h - self.H * scale) / 2.0
        return ox, oy, scale

    def world_to_px(self, x: float, y: float):
        ox, oy, scale = self._layout()
        return int(round(ox + x * scale)), int(round(oy + (self.H - y) * scale))

    def px_to_world(self, px: int, py: int, snap: bool = True):
        ox, oy, scale = self._layout()
        x = (px - ox) / scale
        y = self.H - (py - oy) / scale
        x = max(0.0, min(self.W, x))
        y = max(0.0, min(self.H, y))
        if snap and self.snap_enabled:
            x = round(x / self.snap_step) * self.snap_step
            y = round(y / self.snap_step) * self.snap_step
        return _r(x), _r(y)

    def push_undo(self):
        self.undo_stack.append(copy.deepcopy(self.data))
        if len(self.undo_stack) > 50:
            self.undo_stack.pop(0)

    def undo(self):
        if self.undo_stack:
            self.data = self.undo_stack.pop()
            self.drag_start = None
            self.status_msg = "Undid last change."
            self.status_ok = True

    def add_segment(self, p1, p2):
        if _same_pt(p1, p2):
            return
        self.push_undo()
        seg = [list(p1), list(p2)]
        twin = _rot_seg(seg, self.W, self.H)
        self.data["walls"]["segments"].append(seg)
        if not _same_seg(seg, twin):
            self.data["walls"]["segments"].append(twin)
        self.status_msg = f"Added mirrored segment ({seg[0]} -> {seg[1]})."
        self.status_ok = True

    def add_box(self, p1, p2):
        x = _r(min(p1[0], p2[0]))
        y = _r(min(p1[1], p2[1]))
        w = _r(abs(p2[0] - p1[0]))
        h = _r(abs(p2[1] - p1[1]))
        if w < 0.5 or h < 0.5:
            return
        self.push_undo()
        box = [x, y, w, h]
        twin = _rot_box(box, self.W, self.H)
        self.data["walls"]["boxes"].append(box)
        if not _same_box(box, twin):
            self.data["walls"]["boxes"].append(twin)
        self.status_msg = f"Added mirrored box {box}."
        self.status_ok = True

    def add_spawn(self, p1, p2):
        if len(self.data["spawns"]["red"]) >= self.physics.max_team_size:
            self.status_msg = f"Max {self.physics.max_team_size} spawns per team reached."
            self.status_ok = False
            return
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        hd = round(math.degrees(math.atan2(dy, dx)), 1) if math.hypot(dx, dy) > 0.2 else 0.0
        self.push_undo()
        self.data["spawns"]["red"].append([p1[0], p1[1], hd])
        self.data["spawns"]["blue"].append([*_rot_pt(p1, self.W, self.H), round((hd + 180.0) % 360.0, 1)])
        self.status_msg = f"Added spawn [{p1[0]}, {p1[1]}, {hd}] + Blue twin."
        self.status_ok = True

    def set_base(self, pt):
        self.push_undo()
        r = float(self.data["bases"]["red"][2])
        self.data["bases"]["red"] = [pt[0], pt[1], r]
        self.data["bases"]["blue"] = [*_rot_pt(pt, self.W, self.H), r]
        self.status_msg = f"Moved Red/Blue bases to {pt} / {_rot_pt(pt, self.W, self.H)}."
        self.status_ok = True

    def set_flag(self, pt):
        self.push_undo()
        self.data["flags"]["red"] = [pt[0], pt[1]]
        self.data["flags"]["blue"] = _rot_pt(pt, self.W, self.H)
        self.status_msg = f"Moved Red/Blue flags to {pt} / {_rot_pt(pt, self.W, self.H)}."
        self.status_ok = True

    def erase_near(self, pt):
        px, py = pt
        # 1. Spawns (keep at least 1)
        if len(self.data["spawns"]["red"]) > 1:
            for i, s in enumerate(self.data["spawns"]["red"]):
                if math.hypot(px - s[0], py - s[1]) < 1.2 or math.hypot(px - (self.W - s[0]), py - (self.H - s[1])) < 1.2:
                    self.push_undo()
                    self.data["spawns"]["red"].pop(i)
                    self.data["spawns"]["blue"].pop(i)
                    self.status_msg = "Removed spawn pair."
                    self.status_ok = True
                    return
        # 2. Segments
        segs = self.data["walls"]["segments"]
        for i, seg in enumerate(segs):
            if _dist_pt_seg(px, py, seg[0][0], seg[0][1], seg[1][0], seg[1][1]) < 1.0:
                self.push_undo()
                twin = _rot_seg(seg, self.W, self.H)
                self.data["walls"]["segments"] = [s for j, s in enumerate(segs) if j != i and not _same_seg(s, twin)]
                self.status_msg = "Removed segment (+ symmetric twin)."
                self.status_ok = True
                return
        # 3. Boxes
        boxes = self.data["walls"]["boxes"]
        for i, b in enumerate(boxes):
            bx, by, bw, bh = b
            if bx - 0.5 <= px <= bx + bw + 0.5 and by - 0.5 <= py <= by + bh + 0.5:
                self.push_undo()
                twin = _rot_box(b, self.W, self.H)
                self.data["walls"]["boxes"] = [x for j, x in enumerate(boxes) if j != i and not _same_box(x, twin)]
                self.status_msg = "Removed box (+ symmetric twin)."
                self.status_ok = True
                return

    def save(self):
        save_map_yaml(self.map_path, self.data)
        try:
            compile_arena(self.map_path, self.physics)
            self.status_msg = f"Saved & validated: {self.map_path.name}"
            self.status_ok = True
        except Exception as exc:
            self.status_msg = f"Saved, but validation failed: {exc}"
            self.status_ok = False

    def draw(self, surf, font):
        surf.fill(BG_COLOR)
        pygame.draw.rect(surf, HUD_BG, (0, 0, self.win_w, self.header_h))
        pygame.draw.rect(surf, HUD_BG, (0, self.win_h - self.footer_h, self.win_w, self.footer_h))

        _, _, scale = self._layout()
        tl = self.world_to_px(0.0, self.H)
        br = self.world_to_px(self.W, 0.0)

        # Grid
        for gx in range(0, int(self.W) + 1):
            px, _ = self.world_to_px(gx, 0.0)
            col = GRID_MAJOR if gx % 5 == 0 else GRID_COLOR
            pygame.draw.line(surf, col, (px, tl[1]), (px, br[1]), 1)
        for gy in range(0, int(self.H) + 1):
            _, py = self.world_to_px(0.0, gy)
            col = GRID_MAJOR if gy % 5 == 0 else GRID_COLOR
            pygame.draw.line(surf, col, (tl[0], py), (br[0], py), 1)
        pygame.draw.rect(surf, WALL_COLOR, (tl[0], tl[1], br[0] - tl[0], br[1] - tl[1]), 2)

        # Bases
        for team, fill, edge in (("red", RED_BASE_FILL, RED_COLOR), ("blue", BLUE_BASE_FILL, BLUE_COLOR)):
            bx, by, br_m = self.data["bases"][team]
            cx, cy = self.world_to_px(bx, by)
            r_px = max(3, int(round(br_m * scale)))
            pygame.draw.circle(surf, fill, (cx, cy), r_px)
            pygame.draw.circle(surf, edge, (cx, cy), r_px, 2)

        # Boxes & Segments
        for x, y, w, h in self.data["walls"]["boxes"]:
            p_tl = self.world_to_px(x, y + h)
            p_br = self.world_to_px(x + w, y)
            pygame.draw.rect(surf, WALL_COLOR, (p_tl[0], p_tl[1], p_br[0] - p_tl[0], p_br[1] - p_tl[1]), 3)
        for a, b in self.data["walls"]["segments"]:
            pygame.draw.line(surf, WALL_COLOR, self.world_to_px(*a), self.world_to_px(*b), 3)

        # Flags
        fr = max(5, int(round(float(self.data["flags"]["radius_m"]) * scale)))
        for team, col in (("red", RED_COLOR), ("blue", BLUE_COLOR)):
            fx, fy = self.world_to_px(*self.data["flags"][team])
            pts = [(fx, fy - fr), (fx + fr, fy), (fx, fy + fr), (fx - fr, fy)]
            pygame.draw.polygon(surf, col, pts)
            pygame.draw.polygon(surf, TEXT_COLOR, pts, 1)

        # Spawns
        ar = max(4, int(round(self.agent_radius * scale)))
        for team, col in (("red", RED_COLOR), ("blue", BLUE_COLOR)):
            for sx, sy, hd in self.data["spawns"][team]:
                cx, cy = self.world_to_px(sx, sy)
                pygame.draw.circle(surf, col, (cx, cy), ar, 2)
                rad = math.radians(hd)
                pygame.draw.line(surf, col, (cx, cy), (cx + int(math.cos(rad) * (ar + 10)), cy - int(math.sin(rad) * (ar + 10))), 2)

        # Live drag preview (+ mirrored preview)
        mx, my = pygame.mouse.get_pos()
        wpt = self.px_to_world(mx, my)
        tool = self.TOOLS[self.tool_idx]
        if self.drag_start is not None:
            if tool == "segment":
                pygame.draw.line(surf, PREVIEW_COLOR, self.world_to_px(*self.drag_start), self.world_to_px(*wpt), 2)
                t1, t2 = _rot_seg([self.drag_start, wpt], self.W, self.H)
                pygame.draw.line(surf, PREVIEW_COLOR, self.world_to_px(*t1), self.world_to_px(*t2), 1)
            elif tool == "box":
                for bx0, by0, bx1, by1 in (
                    (min(self.drag_start[0], wpt[0]), min(self.drag_start[1], wpt[1]), max(self.drag_start[0], wpt[0]), max(self.drag_start[1], wpt[1])),
                    (min(self.W - self.drag_start[0], self.W - wpt[0]), min(self.H - self.drag_start[1], self.H - wpt[1]), max(self.W - self.drag_start[0], self.W - wpt[0]), max(self.H - self.drag_start[1], self.H - wpt[1])),
                ):
                    p_tl = self.world_to_px(bx0, by1)
                    p_br = self.world_to_px(bx1, by0)
                    pygame.draw.rect(surf, PREVIEW_COLOR, (p_tl[0], p_tl[1], p_br[0] - p_tl[0], p_br[1] - p_tl[1]), 2)
            elif tool == "spawn":
                pygame.draw.line(surf, PREVIEW_COLOR, self.world_to_px(*self.drag_start), self.world_to_px(*wpt), 2)

        # HUD
        segs = segment_count(self.data)
        seg_col = WARN_COLOR if segs > self.physics.max_segments else TEXT_COLOR
        top_txt = f"Tool [1-6]: {tool.upper()}   |   Snap(G): {self.snap_step if self.snap_enabled else 'OFF'}m   |   Cursor: ({wpt[0]:.1f}, {wpt[1]:.1f})   |   Segs: {segs}/{self.physics.max_segments}"
        surf.blit(font.render(top_txt, True, seg_col), (14, 13))
        bot_txt = f"[Z] Undo  [S] Save  [Esc] Quit   |   {self.status_msg}"
        surf.blit(font.render(bot_txt, True, OK_COLOR if self.status_ok else WARN_COLOR), (14, self.win_h - 25))

    def run(self):
        pygame.init()
        screen = pygame.display.set_mode((self.win_w, self.win_h), pygame.RESIZABLE)
        pygame.display.set_caption(f"DECO-SWARM Symmetric Map Editor — {self.map_path.name}")
        font = pygame.font.SysFont("monospace", 15, bold=True)
        clock = pygame.time.Clock()

        running = True
        while running:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.VIDEORESIZE:
                    self.win_w, self.win_h = max(640, ev.w), max(480, ev.h)
                elif ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE:
                        running = False
                    elif ev.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5, pygame.K_6):
                        self.tool_idx = ev.key - pygame.K_1
                        self.drag_start = None
                    elif ev.key == pygame.K_g:
                        self.snap_enabled = not self.snap_enabled
                    elif ev.key == pygame.K_z:
                        self.undo()
                    elif ev.key == pygame.K_s:
                        self.save()
                elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                    wpt = self.px_to_world(*ev.pos)
                    tool = self.TOOLS[self.tool_idx]
                    if tool in ("segment", "box", "spawn"):
                        self.drag_start = wpt
                    elif tool == "base":
                        self.set_base(wpt)
                    elif tool == "flag":
                        self.set_flag(wpt)
                    elif tool == "erase":
                        self.erase_near(wpt)
                elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and self.drag_start is not None:
                    wpt = self.px_to_world(*ev.pos)
                    tool = self.TOOLS[self.tool_idx]
                    if tool == "segment":
                        self.add_segment(self.drag_start, wpt)
                    elif tool == "box":
                        self.add_box(self.drag_start, wpt)
                    elif tool == "spawn":
                        self.add_spawn(self.drag_start, wpt)
                    self.drag_start = None
                elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 3:
                    self.drag_start = None

            self.draw(screen, font)
            pygame.display.flip()
            clock.tick(60)
        pygame.quit()


def main() -> int:
    parser = argparse.ArgumentParser(description="Interactive rotate_180 symmetric map editor.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--map", type=Path, help="Existing map YAML to edit")
    group.add_argument("--new", type=Path, help="Path for a new map YAML")
    parser.add_argument("--size", type=float, nargs=2, default=[60.0, 40.0], metavar=("W", "H"), help="Arena size in meters for --new")
    args = parser.parse_args()

    cfg = load_all(ROOT / "configs")
    if args.map:
        map_path = args.map if args.map.is_absolute() else (ROOT / args.map)
        data = yaml.safe_load(map_path.read_text(encoding="utf-8"))
    else:
        map_path = args.new if args.new.is_absolute() else (ROOT / args.new)
        data = default_map(map_path.stem, float(args.size[0]), float(args.size[1]))

    MapEditor(map_path, data, cfg.simulation.physics, cfg.agent.body.radius_m).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
