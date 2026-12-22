"""Read-only 5-layer Pygame renderer for 2D Capture the Flag (ported from main, meters + y up)."""

import math
from typing import Sequence

import jax
import numpy as np
import pygame

from src.sim.raycast import RAY_FEATURES
from src.sim.state import HOME, EnvState, carrying_mask

from .camera import Camera

BG_COLOR = (24, 28, 36)
WALL_COLOR = (180, 190, 205)
RED_SOLID = (231, 76, 60)
BLUE_SOLID = (52, 152, 219)
RED_FILL = (231, 76, 60, 70)
BLUE_FILL = (52, 152, 219, 70)
HEADING_COLOR = (241, 196, 15)
CARRIER_RING = (241, 196, 15)
BEAM_COLOR = (120, 240, 255)
RAY_WALL = (231, 76, 60, 55)
RAY_ALLY = (46, 204, 113, 110)
RAY_ENEMY = (243, 156, 18, 130)
HUD_TEXT = (235, 240, 245)
TEAM_SOLID = (RED_SOLID, BLUE_SOLID)
TEAM_FILL = (RED_FILL, BLUE_FILL)
HEADING_TIP_M = 0.4  # heading line sticks out this far past the body


def rays_from_obs(obs, env) -> np.ndarray:
    """(N, obs_size) observation -> (N, R, RAY_FEATURES) ray features for drawing."""
    r = env.cfg.agent.perception.ray_count
    return np.asarray(obs)[:, : r * RAY_FEATURES].reshape(-1, r, RAY_FEATURES)


class PygameRenderer:
    """Strictly read-only 5-layer 2D CTF viewer. Never mutates the simulation state."""

    def __init__(self, width: int, height: int, title: str = "DECO-SWARM v2") -> None:
        pygame.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption(title)
        self.overlay = pygame.Surface((width, height), pygame.SRCALPHA)
        self.font = pygame.font.SysFont("monospace", 15)
        self.score_font = pygame.font.SysFont("monospace", 22, bold=True)

    def _draw_zones_and_flags(self, camera: Camera, arena, state) -> None:
        """Layer 1: translucent red/blue bases and flags (a carried flag rides on its carrier)."""
        flag_r = float(arena.flag_radius)
        for t in (0, 1):
            base = arena.base[t]
            center = camera.world_to_screen(float(base[0]), float(base[1]))
            rad = camera.scale_to_screen(float(base[2]))
            pygame.draw.circle(self.overlay, TEAM_FILL[t], center, rad)
            pygame.draw.circle(self.screen, TEAM_SOLID[t], center, rad, 2)

        for t in (0, 1):
            fc = camera.world_to_screen(float(state.flag_pos[t, 0]), float(state.flag_pos[t, 1]))
            fr = camera.scale_to_screen(flag_r)
            is_home = int(state.flag_state[t]) == HOME
            pygame.draw.circle(self.screen, TEAM_SOLID[t], fc, fr, 2 if is_home else 3)
            pygame.draw.circle(self.screen, (255, 255, 255), fc, max(2, fr // 3))

    def _draw_walls(self, camera: Camera, arena, state) -> None:
        """Layer 2: active arena walls and live sliding gates."""
        for seg, active in zip(arena.segments, arena.segment_mask):
            if not active:
                continue
            p1 = camera.world_to_screen(float(seg[0]), float(seg[1]))
            p2 = camera.world_to_screen(float(seg[2]), float(seg[3]))
            pygame.draw.line(self.screen, WALL_COLOR, p1, p2, 2)
        if state.gate_u.shape[0] == arena.gate_mask.shape[0]:
            for ga, gb, u, active in zip(arena.gate_a, arena.gate_b, state.gate_u, arena.gate_mask):
                if not active:
                    continue
                a1 = camera.world_to_screen(float(ga[0]), float(ga[1]))
                a2 = camera.world_to_screen(float(ga[2]), float(ga[3]))
                b1 = camera.world_to_screen(float(gb[0]), float(gb[1]))
                b2 = camera.world_to_screen(float(gb[2]), float(gb[3]))
                pygame.draw.line(self.screen, (90, 95, 110), a1, b1, 1)
                pygame.draw.line(self.screen, (90, 95, 110), a2, b2, 1)
                uf = float(u)
                g1 = camera.world_to_screen(float(ga[0] + uf * (gb[0] - ga[0])), float(ga[1] + uf * (gb[1] - ga[1])))
                g2 = camera.world_to_screen(float(ga[2] + uf * (gb[2] - ga[2])), float(ga[3] + uf * (gb[3] - ga[3])))
                pygame.draw.line(self.screen, (255, 190, 70), g1, g2, 3)

    def _draw_rays(self, camera: Camera, env, state, rays: np.ndarray, agent_idx: int) -> None:
        """Layer 3: toggleable solid-layer rays of the watched agent, exactly as it observes them."""
        if not bool(state.alive[agent_idx]):
            return
        p = env.cfg.agent.perception
        pos = state.pos[agent_idx]
        origin_s = camera.world_to_screen(float(pos[0]), float(pos[1]))
        rel = np.linspace(-p.fov_deg / 2, p.fov_deg / 2, p.ray_count)
        angles = np.deg2rad(float(state.heading_deg[agent_idx]) + rel)

        for r, th in zip(rays[agent_idx], angles):
            dist = float(r[0]) * p.max_range_m
            end_s = camera.world_to_screen(float(pos[0]) + math.cos(th) * dist, float(pos[1]) + math.sin(th) * dist)
            if r[3] > 0.5:
                col = RAY_ENEMY
            elif r[2] > 0.5:
                col = RAY_ALLY
            else:
                col = RAY_WALL
            pygame.draw.line(self.overlay, col, origin_s, end_s, 1)
            if r[1] > 0.5 or r[2] > 0.5 or r[3] > 0.5:
                pygame.draw.circle(self.screen, col[:3], end_s, 2)

    def _draw_agents_and_beams(self, camera: Camera, env, state, watched_idx: int) -> None:
        """Layer 4: agents, team colors, headings, flag-carrier rings and laser beams."""
        radius = env.cfg.agent.body.radius_m
        rad_s = camera.scale_to_screen(radius)
        carrying = np.asarray(carrying_mask(state.flag_state, state.flag_carrier, env.num_agents))
        teams = np.asarray(env.team)

        for i in range(env.num_agents):
            col = TEAM_SOLID[int(teams[i])]
            x, y = float(state.pos[i, 0]), float(state.pos[i, 1])
            center = camera.world_to_screen(x, y)

            if not bool(state.alive[i]):
                pygame.draw.circle(self.screen, col, center, rad_s, 1)   # waiting to respawn
                continue

            if bool(state.beam_fired[i]):
                b_end = camera.world_to_screen(float(state.beam_end[i, 0]), float(state.beam_end[i, 1]))
                pygame.draw.line(self.screen, BEAM_COLOR, center, b_end, 3)

            pygame.draw.circle(self.screen, col, center, rad_s)
            if i == watched_idx:
                pygame.draw.circle(self.screen, (255, 255, 255), center, rad_s + 2, 1)
            if carrying[i]:
                pygame.draw.circle(self.screen, CARRIER_RING, center, rad_s + 4, 2)

            h = math.radians(float(state.heading_deg[i]))
            tip = camera.world_to_screen(x + math.cos(h) * (radius + HEADING_TIP_M),
                                         y + math.sin(h) * (radius + HEADING_TIP_M))
            pygame.draw.line(self.screen, HEADING_COLOR, center, tip, 2)

    def render(
        self,
        camera: Camera,
        env,
        state: EnvState,
        rays: np.ndarray | None = None,
        watched_idx: int = 0,
        show_rays: bool = True,
        fps: float = 0.0,
        hud_lines: Sequence[str] = (),
    ) -> None:
        """Render one complete read-only frame in 5 ordered layers.

        rays: (N, R, RAY_FEATURES), e.g. rays_from_obs(obs, env).
        """
        arena = jax.device_get(env.arena_of(state))
        state = jax.device_get(state)
        self.screen.fill(BG_COLOR)
        self.overlay.fill((0, 0, 0, 0))

        self._draw_zones_and_flags(camera, arena, state)
        self._draw_walls(camera, arena, state)
        if show_rays and rays is not None:
            self._draw_rays(camera, env, state, rays, watched_idx)
        self._draw_agents_and_beams(camera, env, state, watched_idx)

        self.screen.blit(self.overlay, (0, 0))

        # Layer 5: top-center scoreboard and top-left telemetry
        score = np.asarray(state.score)
        score_surf = self.score_font.render(f"RED {int(score[0])}  -  {int(score[1])} BLUE", True, HUD_TEXT)
        self.screen.blit(score_surf, (self.width // 2 - score_surf.get_width() // 2, 10))
        lines = [f"FPS: {fps:.1f} | Zoom: {camera.zoom:.2f}x", *hud_lines]
        for idx, text in enumerate(lines):
            surf = self.font.render(text, True, HUD_TEXT)
            self.screen.blit(surf, (12, 12 + idx * 18))

        pygame.display.flip()

    def close(self) -> None:
        """Shut down Pygame cleanly."""
        pygame.quit()
