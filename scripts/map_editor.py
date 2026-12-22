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


def _mirror_x_pt(p, W):
    return [_r(W - p[0]), _r(p[1])]


def _mirror_y_pt(p, H):
    return [_r(p[0]), _r(H - p[1])]


def _rot_box(b, W, H):
    x, y, w, h = b
    return [_r(W - x - w), _r(H - y - h), _r(w), _r(h)]


def _mirror_x_box(b, W):
    x, y, w, h = b
    return [_r(W - x - w), _r(y), _r(w), _r(h)]


def _mirror_y_box(b, H):
    x, y, w, h = b
    return [_r(x), _r(H - y - h), _r(w), _r(h)]


def _rot_seg(s, W, H):
    return [_rot_pt(s[0], W, H), _rot_pt(s[1], W, H)]


def _mirror_x_seg(s, W):
    return [_mirror_x_pt(s[0], W), _mirror_x_pt(s[1], W)]


def _mirror_y_seg(s, H):
    return [_mirror_y_pt(s[0], H), _mirror_y_pt(s[1], H)]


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
    moving_gates = data["walls"].get("moving_gates") or []
    if moving_gates:
        lines.append("  moving_gates:")
        for g in moving_gates:
            ga, gb = g["a"], g["b"]
            sp = float(g["speed_mps"])
            dw = float(g["dwell_s"])
            lines.append(f"    - a: [{_fmt_list(ga[0])}, {_fmt_list(ga[1])}]")
            lines.append(f"      b: [{_fmt_list(gb[0])}, {_fmt_list(gb[1])}]")
            lines.append(f"      speed_mps: {sp:.2f}".rstrip("0").rstrip(".") if "." in f"{sp:.2f}" else f"      speed_mps: {sp:.2f}")
            lines.append(f"      dwell_s: {dw:.2f}".rstrip("0").rstrip(".") if "." in f"{dw:.2f}" else f"      dwell_s: {dw:.2f}")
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
    TOOLS = ("segment", "box", "spawn", "base", "flag", "erase", "gate")
    MIRROR_MODES = ("rotate_180", "mirror_x", "4-way")

    def __init__(self, map_path: Path, data: dict, physics, agent_radius: float):
        self.map_path = map_path
        self.data = data
        self.physics = physics
        self.agent_radius = agent_radius
        self.undo_stack = []
        self.tool_idx = 0
        sym = data.get("symmetry", "rotate_180")
        self.mirror_idx = self.MIRROR_MODES.index(sym) if sym in self.MIRROR_MODES else 0
        self.snap_step = 0.5
        self.snap_enabled = True
        self.drag_start = None
        self.gate_a_pending = None
        self.gate_speed = min(2.0, float(physics.max_wall_speed_mps))
        self.gate_dwell = 3.0
        self.status_msg = "Ready. [7] gate, [M] mirror, [Y] flip-Y, [Shift+S] save copy."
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
            self.gate_a_pending = None
            self.status_msg = "Undid last change."
            self.status_ok = True

    @property
    def mirror_mode(self) -> str:
        return self.MIRROR_MODES[self.mirror_idx]

    def _twin_pt(self, p):
        if self.mirror_mode == "mirror_x":
            return _mirror_x_pt(p, self.W), lambda h: round((180.0 - h) % 360.0, 1)
        return _rot_pt(p, self.W, self.H), lambda h: round((h + 180.0) % 360.0, 1)

    def _sym_segs(self, seg):
        cands = [seg]
        if self.mirror_mode in ("rotate_180", "4-way"):
            cands.append(_rot_seg(seg, self.W, self.H))
        if self.mirror_mode in ("mirror_x", "4-way"):
            cands.append(_mirror_x_seg(seg, self.W))
        if self.mirror_mode == "4-way":
            cands.append(_mirror_y_seg(seg, self.H))
        out = []
        for s in cands:
            if not any(_same_seg(s, e) for e in out):
                out.append(s)
        return out

    def _sym_boxes(self, box):
        cands = [box]
        if self.mirror_mode in ("rotate_180", "4-way"):
            cands.append(_rot_box(box, self.W, self.H))
        if self.mirror_mode in ("mirror_x", "4-way"):
            cands.append(_mirror_x_box(box, self.W))
        if self.mirror_mode == "4-way":
            cands.append(_mirror_y_box(box, self.H))
        out = []
        for b in cands:
            if not any(_same_box(b, e) for e in out):
                out.append(b)
        return out

    def cycle_mirror_mode(self):
        self.push_undo()
        self.mirror_idx = (self.mirror_idx + 1) % len(self.MIRROR_MODES)
        self.data["symmetry"] = "mirror_x" if self.mirror_mode == "mirror_x" else "rotate_180"
        # Re-sync Blue base, flag, and spawns from Red so existing items stay valid
        rb = self.data["bases"]["red"]
        rf = self.data["flags"]["red"]
        b_pt, _ = self._twin_pt(rb[:2])
        f_pt, _ = self._twin_pt(rf)
        self.data["bases"]["blue"] = [*b_pt, rb[2]]
        self.data["flags"]["blue"] = f_pt
        new_blue = []
        for sx, sy, hd in self.data["spawns"]["red"]:
            spt, shd = self._twin_pt([sx, sy])
            new_blue.append([*spt, shd(hd)])
        self.data["spawns"]["blue"] = new_blue
        self.status_msg = f"Mirror mode: {self.mirror_mode} (YAML symmetry: {self.data['symmetry']})."
        self.status_ok = True

    def flip_y(self):
        self.push_undo()
        H = self.H
        self.data["walls"]["segments"] = [_mirror_y_seg(s, H) for s in self.data["walls"]["segments"]]
        self.data["walls"]["boxes"] = [_mirror_y_box(b, H) for b in self.data["walls"]["boxes"]]
        if self.data["walls"].get("moving_gates"):
            self.data["walls"]["moving_gates"] = [
                {**g, "a": _mirror_y_seg(g["a"], H), "b": _mirror_y_seg(g["b"], H)}
                for g in self.data["walls"]["moving_gates"]
            ]
        for team in ("red", "blue"):
            bx, by, br = self.data["bases"][team]
            self.data["bases"][team] = [_r(bx), _r(H - by), br]
            fx, fy = self.data["flags"][team]
            self.data["flags"][team] = [_r(fx), _r(H - fy)]
            self.data["spawns"][team] = [[_r(sx), _r(H - sy), round((-hd) % 360.0, 1)] for sx, sy, hd in self.data["spawns"][team]]
        self.status_msg = "Flipped entire map vertically (y -> H - y)."
        self.status_ok = True

    def _sym_gates(self, seg_a, seg_b):
        pairs = [(seg_a, seg_b)]
        if self.mirror_mode in ("rotate_180", "4-way"):
            pairs.append((_rot_seg(seg_a, self.W, self.H), _rot_seg(seg_b, self.W, self.H)))
        if self.mirror_mode in ("mirror_x", "4-way"):
            pairs.append((_mirror_x_seg(seg_a, self.W), _mirror_x_seg(seg_b, self.W)))
        if self.mirror_mode == "4-way":
            pairs.append((_mirror_y_seg(seg_a, self.H), _mirror_y_seg(seg_b, self.H)))
        out = []
        for a, b in pairs:
            if not any(_same_seg(a, ea) and _same_seg(b, eb) for ea, eb in out):
                out.append((a, b))
        return out

    def _find_gate_near(self, pt):
        """Return index of a moving gate near ``pt``, or None."""
        px, py = pt
        gates = self.data["walls"].get("moving_gates") or []
        for i, g in enumerate(gates):
            ga, gb = g["a"], g["b"]
            if (_dist_pt_seg(px, py, ga[0][0], ga[0][1], ga[1][0], ga[1][1]) < 1.2
                    or _dist_pt_seg(px, py, gb[0][0], gb[0][1], gb[1][0], gb[1][1]) < 1.2):
                return i
        return None

    def adjust_gate_param(self, field: str, delta: float, pt):
        """Adjust speed_mps or dwell_s for hovered gate (+ twins), else for new gates."""
        lo, hi = (0.5, float(self.physics.max_wall_speed_mps)) if field == "speed_mps" else (0.0, 20.0)
        idx = self._find_gate_near(pt)
        if idx is None:
            if field == "speed_mps":
                self.gate_speed = max(lo, min(hi, round(self.gate_speed + delta, 2)))
                self.status_msg = f"Default gate speed: {self.gate_speed:.1f} m/s (hover a gate to edit it)."
            else:
                self.gate_dwell = max(lo, min(hi, round(self.gate_dwell + delta, 2)))
                self.status_msg = f"Default gate dwell: {self.gate_dwell:.1f} s (hover a gate to edit it)."
            self.status_ok = True
            return
        gates = self.data["walls"]["moving_gates"]
        target = gates[idx]
        new_val = max(lo, min(hi, round(float(target[field]) + delta, 2)))
        twins = self._sym_gates(target["a"], target["b"])
        self.push_undo()
        updated = 0
        for g in gates:
            if any(_same_seg(g["a"], ta) and _same_seg(g["b"], tb) for ta, tb in twins):
                g[field] = new_val
                updated += 1
        unit = "m/s" if field == "speed_mps" else "s"
        self.status_msg = f"Updated {updated} gate(s): {field} = {new_val:.1f} {unit}."
        self.status_ok = True

    def add_gate(self, seg_a, seg_b):
        gates = self.data["walls"].get("moving_gates") or []
        twins = self._sym_gates(seg_a, seg_b)
        if len(gates) + len(twins) > self.physics.max_moving_walls:
            self.status_msg = f"Exceeds max_moving_walls={self.physics.max_moving_walls}."
            self.status_ok = False
            return
        self.push_undo()
        new_entries = [
            {"a": a, "b": b, "speed_mps": round(self.gate_speed, 2), "dwell_s": round(self.gate_dwell, 2)}
            for a, b in twins
        ]
        self.data["walls"]["moving_gates"] = [*gates, *new_entries]
        self.status_msg = f"Added {len(new_entries)} gate(s) ({self.gate_speed:.1f} m/s, dwell {self.gate_dwell:.1f} s)."
        self.status_ok = True

    def add_segment(self, p1, p2):
        if _same_pt(p1, p2):
            return
        self.push_undo()
        seg = [list(p1), list(p2)]
        twins = self._sym_segs(seg)
        self.data["walls"]["segments"].extend(twins)
        self.status_msg = f"Added {len(twins)} segment(s) ({self.mirror_mode})."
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
        twins = self._sym_boxes(box)
        self.data["walls"]["boxes"].extend(twins)
        self.status_msg = f"Added {len(twins)} box(es) ({self.mirror_mode})."
        self.status_ok = True

    def add_spawn(self, p1, p2):
        if len(self.data["spawns"]["red"]) >= self.physics.max_team_size:
            self.status_msg = f"Max {self.physics.max_team_size} spawns per team reached."
            self.status_ok = False
            return
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        hd = round(math.degrees(math.atan2(dy, dx)), 1) if math.hypot(dx, dy) > 0.2 else 0.0
        self.push_undo()
        twin_pt, twin_hd = self._twin_pt(p1)
        self.data["spawns"]["red"].append([p1[0], p1[1], hd])
        self.data["spawns"]["blue"].append([*twin_pt, twin_hd(hd)])
        self.status_msg = f"Added spawn [{p1[0]}, {p1[1]}, {hd}] + Blue twin ({self.mirror_mode})."
        self.status_ok = True

    def set_base(self, pt):
        self.push_undo()
        r = float(self.data["bases"]["red"][2])
        twin_pt, _ = self._twin_pt(pt)
        self.data["bases"]["red"] = [pt[0], pt[1], r]
        self.data["bases"]["blue"] = [*twin_pt, r]
        self.status_msg = f"Moved Red/Blue bases to {pt} / {twin_pt}."
        self.status_ok = True

    def set_flag(self, pt):
        self.push_undo()
        twin_pt, _ = self._twin_pt(pt)
        self.data["flags"]["red"] = [pt[0], pt[1]]
        self.data["flags"]["blue"] = twin_pt
        self.status_msg = f"Moved Red/Blue flags to {pt} / {twin_pt}."
        self.status_ok = True

    def erase_near(self, pt):
        px, py = pt
        # 1. Spawns (keep at least 1)
        if len(self.data["spawns"]["red"]) > 1:
            for i, (sr, sb) in enumerate(zip(self.data["spawns"]["red"], self.data["spawns"]["blue"])):
                if math.hypot(px - sr[0], py - sr[1]) < 1.2 or math.hypot(px - sb[0], py - sb[1]) < 1.2:
                    self.push_undo()
                    self.data["spawns"]["red"].pop(i)
                    self.data["spawns"]["blue"].pop(i)
                    self.status_msg = "Removed spawn pair."
                    self.status_ok = True
                    return
        # 2. Moving gates
        gates = self.data["walls"].get("moving_gates") or []
        for g in gates:
            ga, gb = g["a"], g["b"]
            if (_dist_pt_seg(px, py, ga[0][0], ga[0][1], ga[1][0], ga[1][1]) < 1.0
                    or _dist_pt_seg(px, py, gb[0][0], gb[0][1], gb[1][0], gb[1][1]) < 1.0):
                self.push_undo()
                twins = self._sym_gates(ga, gb)
                kept = [x for x in gates if not any(_same_seg(x["a"], ta) and _same_seg(x["b"], tb) for ta, tb in twins)]
                if kept:
                    self.data["walls"]["moving_gates"] = kept
                else:
                    self.data["walls"].pop("moving_gates", None)
                self.status_msg = "Removed gate (+ symmetric twins)."
                self.status_ok = True
                return
        # 3. Segments
        segs = self.data["walls"]["segments"]
        for i, seg in enumerate(segs):
            if _dist_pt_seg(px, py, seg[0][0], seg[0][1], seg[1][0], seg[1][1]) < 1.0:
                self.push_undo()
                twins = self._sym_segs(seg)
                self.data["walls"]["segments"] = [s for s in segs if not any(_same_seg(s, t) for t in twins)]
                self.status_msg = "Removed segment (+ symmetric twins)."
                self.status_ok = True
                return
        # 3. Boxes
        boxes = self.data["walls"]["boxes"]
        for i, b in enumerate(boxes):
            bx, by, bw, bh = b
            if bx - 0.5 <= px <= bx + bw + 0.5 and by - 0.5 <= py <= by + bh + 0.5:
                self.push_undo()
                twins = self._sym_boxes(b)
                self.data["walls"]["boxes"] = [x for x in boxes if not any(_same_box(x, t) for t in twins)]
                self.status_msg = "Removed box (+ symmetric twins)."
                self.status_ok = True
                return

    def save(self, target_path: Path | None = None):
        dest = target_path or self.map_path
        self.data["name"] = dest.stem
        save_map_yaml(dest, self.data)
        try:
            compile_arena(dest, self.physics)
            self.map_path = dest
            self.status_msg = f"Saved & validated: {dest.name}"
            self.status_ok = True
        except Exception as exc:
            self.status_msg = f"Saved, but validation failed: {exc}"
            self.status_ok = False

    def save_copy(self):
        stem = self.map_path.stem
        idx = 2
        while True:
            cand = self.map_path.with_name(f"{stem}_v{idx}.yaml")
            if not cand.exists():
                self.save(cand)
                return
            idx += 1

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
        for g in self.data["walls"].get("moving_gates") or []:
            ga, gb = g["a"], g["b"]
            a1, a2 = self.world_to_px(*ga[0]), self.world_to_px(*ga[1])
            b1, b2 = self.world_to_px(*gb[0]), self.world_to_px(*gb[1])
            pygame.draw.line(surf, (100, 110, 130), a1, b1, 1)
            pygame.draw.line(surf, (100, 110, 130), a2, b2, 1)
            pygame.draw.line(surf, (70, 210, 230), b1, b2, 2)
            pygame.draw.line(surf, (255, 190, 70), a1, a2, 3)
            mx_g = (a1[0] + a2[0]) // 2
            my_g = (a1[1] + a2[1]) // 2
            lbl = font.render(f"{float(g['speed_mps']):.1f}/{float(g['dwell_s']):.1f}", True, (255, 220, 130))
            surf.blit(lbl, (mx_g + 6, my_g - 8))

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
        if self.gate_a_pending is not None:
            for idx, (s1, s2) in enumerate(self._sym_segs(self.gate_a_pending)):
                pygame.draw.line(surf, (255, 190, 70), self.world_to_px(*s1), self.world_to_px(*s2), 3 if idx == 0 else 1)
        if self.drag_start is not None:
            if tool == "segment":
                for idx, (s1, s2) in enumerate(self._sym_segs([self.drag_start, wpt])):
                    pygame.draw.line(surf, PREVIEW_COLOR, self.world_to_px(*s1), self.world_to_px(*s2), 2 if idx == 0 else 1)
            elif tool == "gate":
                col = (70, 210, 230) if self.gate_a_pending is not None else (255, 190, 70)
                for idx, (s1, s2) in enumerate(self._sym_segs([self.drag_start, wpt])):
                    pygame.draw.line(surf, col, self.world_to_px(*s1), self.world_to_px(*s2), 2 if idx == 0 else 1)
            elif tool == "box":
                bx, by = min(self.drag_start[0], wpt[0]), min(self.drag_start[1], wpt[1])
                bw, bh = abs(wpt[0] - self.drag_start[0]), abs(wpt[1] - self.drag_start[1])
                for idx, (rx, ry, rw, rh) in enumerate(self._sym_boxes([bx, by, bw, bh])):
                    p_tl = self.world_to_px(rx, ry + rh)
                    p_br = self.world_to_px(rx + rw, ry)
                    pygame.draw.rect(surf, PREVIEW_COLOR, (p_tl[0], p_tl[1], p_br[0] - p_tl[0], p_br[1] - p_tl[1]), 2 if idx == 0 else 1)
            elif tool == "spawn":
                pygame.draw.line(surf, PREVIEW_COLOR, self.world_to_px(*self.drag_start), self.world_to_px(*wpt), 2)

        # HUD
        segs = segment_count(self.data)
        gates_n = len(self.data["walls"].get("moving_gates") or [])
        seg_col = WARN_COLOR if segs > self.physics.max_segments or gates_n > self.physics.max_moving_walls else TEXT_COLOR
        top_txt = (f"Tool [1-7]: {tool.upper()}  |  Mirror(M): {self.mirror_mode}  |  "
                   f"({wpt[0]:.1f},{wpt[1]:.1f})  |  Segs: {segs}/{self.physics.max_segments}  "
                   f"Gates: {gates_n}/{self.physics.max_moving_walls}  "
                   f"Spd(Q/E):{self.gate_speed:.1f} Dw(A/D):{self.gate_dwell:.1f}")
        surf.blit(font.render(top_txt, True, seg_col), (14, 13))
        bot_txt = f"[Z] Undo  [Y] FlipY  [S] Save  [Shift+S] Copy  [Esc] Quit   |   {self.status_msg}"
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
                    elif ev.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5, pygame.K_6, pygame.K_7):
                        self.tool_idx = ev.key - pygame.K_1
                        self.drag_start = None
                        self.gate_a_pending = None
                    elif ev.key in (pygame.K_q, pygame.K_LEFTBRACKET):
                        self.adjust_gate_param("speed_mps", -0.5, self.px_to_world(*pygame.mouse.get_pos()))
                    elif ev.key in (pygame.K_e, pygame.K_RIGHTBRACKET):
                        self.adjust_gate_param("speed_mps", 0.5, self.px_to_world(*pygame.mouse.get_pos()))
                    elif ev.key in (pygame.K_a, pygame.K_MINUS):
                        self.adjust_gate_param("dwell_s", -0.5, self.px_to_world(*pygame.mouse.get_pos()))
                    elif ev.key in (pygame.K_d, pygame.K_EQUALS):
                        self.adjust_gate_param("dwell_s", 0.5, self.px_to_world(*pygame.mouse.get_pos()))
                    elif ev.key == pygame.K_g:
                        self.snap_enabled = not self.snap_enabled
                    elif ev.key == pygame.K_m:
                        self.cycle_mirror_mode()
                    elif ev.key == pygame.K_y:
                        self.flip_y()
                    elif ev.key == pygame.K_z:
                        self.undo()
                    elif ev.key == pygame.K_s:
                        if ev.mod & pygame.KMOD_SHIFT:
                            self.save_copy()
                        else:
                            self.save()
                elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                    wpt = self.px_to_world(*ev.pos)
                    tool = self.TOOLS[self.tool_idx]
                    if tool in ("segment", "box", "spawn", "gate"):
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
                    elif tool == "gate":
                        if not _same_pt(self.drag_start, wpt):
                            seg = [list(self.drag_start), list(wpt)]
                            if self.gate_a_pending is None:
                                self.gate_a_pending = seg
                                self.status_msg = "Gate state A set. Drag state B (right-click cancels)."
                                self.status_ok = True
                            else:
                                self.add_gate(self.gate_a_pending, seg)
                                self.gate_a_pending = None
                    elif tool == "box":
                        self.add_box(self.drag_start, wpt)
                    elif tool == "spawn":
                        self.add_spawn(self.drag_start, wpt)
                    self.drag_start = None
                elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 3:
                    self.drag_start = None
                    self.gate_a_pending = None

            self.draw(screen, font)
            pygame.display.flip()
            clock.tick(60)
        pygame.quit()


def parse_args(argv=None) -> argparse.Namespace:
    """Parse CLI arguments for the symmetric map editor."""
    parser = argparse.ArgumentParser(description="Interactive symmetric map editor.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--map", type=Path, help="Existing map YAML to edit")
    group.add_argument("--new", type=Path, help="Path for a new map YAML")
    parser.add_argument("--size", type=float, nargs=2, default=[60.0, 40.0], metavar=("W", "H"), help="Arena size in meters for --new")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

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
