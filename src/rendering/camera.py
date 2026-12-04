"""Virtual 2D camera: world (meters, +y up) <-> screen (pixels, +y down), pan, zoom, follow.

Ported from main's camera; the meter -> pixel conversion (render.camera.pixels_per_meter)
and the y flip happen only here.
"""
from typing import Sequence


class Camera:
    """2D viewport camera centered on world point (x, y)."""

    def __init__(
        self,
        screen_width: int,
        screen_height: int,
        x: float = 0.0,
        y: float = 0.0,
        zoom: float = 0.75,
        min_zoom: float = 0.2,
        max_zoom: float = 4.0,
        pixels_per_meter: float = 20.0,
    ) -> None:
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.x = float(x)
        self.y = float(y)
        self.ppm = float(pixels_per_meter)
        self.min_zoom = float(min_zoom)
        self.max_zoom = float(max_zoom)
        self.zoom = max(self.min_zoom, min(self.max_zoom, float(zoom)))

    @property
    def scale(self) -> float:
        """Screen pixels per world meter at the current zoom."""
        return self.ppm * self.zoom

    def world_to_screen(self, wx: float, wy: float) -> tuple[int, int]:
        """World meters -> integer screen pixels (screen y grows downward)."""
        sx = (wx - self.x) * self.scale + self.screen_width * 0.5
        sy = self.screen_height * 0.5 - (wy - self.y) * self.scale
        return round(sx), round(sy)

    def screen_to_world(self, sx: float, sy: float) -> tuple[float, float]:
        """Screen pixels -> world meters."""
        wx = (sx - self.screen_width * 0.5) / self.scale + self.x
        wy = (self.screen_height * 0.5 - sy) / self.scale + self.y
        return wx, wy

    def scale_to_screen(self, length: float) -> int:
        """World length (m) -> screen pixels (at least 1 px)."""
        return max(1, round(length * self.scale))

    def adjust_zoom(self, factor: float) -> None:
        """Multiply zoom by factor, clamped to [min_zoom, max_zoom]."""
        self.zoom = max(self.min_zoom, min(self.max_zoom, self.zoom * factor))

    def pan(self, dx_screen: float, dy_screen: float) -> None:
        """Drag the view by a screen-pixel mouse delta (the world follows the mouse)."""
        self.x -= dx_screen / self.scale
        self.y += dy_screen / self.scale

    def follow(self, target_pos: Sequence[float], smoothing: float = 0.1) -> None:
        """Smoothly move the camera center toward target_pos (meters)."""
        self.x += (float(target_pos[0]) - self.x) * smoothing
        self.y += (float(target_pos[1]) - self.y) * smoothing
