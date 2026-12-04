"""Camera transforms, headless renderer smoke test and a short headless play.py run."""
import os

os.environ["SDL_VIDEODRIVER"] = "dummy"          # no window needed

import dataclasses
from pathlib import Path

import jax
import numpy as np
import pytest

from src.configs import compile_arena, load_all
from src.envs import CTFEnv
from src.rendering import Camera, PygameRenderer, rays_from_obs

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CFG = load_all(CONFIGS)


def test_camera_transforms_clamp_pan_and_follow():
    cam = Camera(1280, 760, x=30.0, y=20.0, zoom=0.75, min_zoom=0.2, max_zoom=4.0, pixels_per_meter=20.0)
    assert cam.world_to_screen(30.0, 20.0) == (640, 380)
    assert cam.world_to_screen(31.0, 21.0) == (640 + 15, 380 - 15)    # 15 px per m, +y is up
    wx, wy = cam.screen_to_world(655, 365)
    assert wx == pytest.approx(31.0) and wy == pytest.approx(21.0)

    cam.adjust_zoom(100.0)
    assert cam.zoom == 4.0
    cam.adjust_zoom(0.001)
    assert cam.zoom == 0.2

    cam.pan(20.0, -10.0)                                              # drag right and up
    assert cam.x == pytest.approx(30.0 - 20.0 / 4.0)                 # scale = 20 px/m * 0.2
    assert cam.y == pytest.approx(20.0 - 10.0 / 4.0)

    cam.follow([0.0, 0.0], smoothing=0.5)
    assert cam.x == pytest.approx(12.5) and cam.y == pytest.approx(8.75)
    assert cam.scale_to_screen(0.01) == 1


def test_y_axis_points_up():
    cam = Camera(1280, 760, x=30.0, y=20.0)
    assert cam.world_to_screen(30.0, 30.0)[1] < cam.world_to_screen(30.0, 10.0)[1]


def laser_env(map_name="ctf_pillars"):
    tagger = dataclasses.replace(CFG.agent.tagger, enabled=True)
    cfg = dataclasses.replace(CFG, agent=dataclasses.replace(CFG.agent, tagger=tagger))
    return CTFEnv(cfg, compile_arena(CONFIGS / "maps" / f"{map_name}.yaml", cfg.simulation.physics))


def test_renderer_headless_smoke_is_read_only():
    env = laser_env()
    obs, state = env.reset(jax.random.key(0))
    actions = np.zeros((env.num_agents, 4), np.int32)
    actions[:, 3] = 1                                                 # everybody fires -> beams drawn
    obs, state, *_ = env.step(jax.random.key(1), state, actions)
    before = [np.asarray(x).copy() for x in jax.tree.leaves(state)]

    renderer = PygameRenderer(320, 240, "Test")
    cam = Camera(320, 240, x=30.0, y=20.0, zoom=0.25)
    rays = rays_from_obs(obs, env)
    assert rays.shape == (env.num_agents, CFG.agent.perception.ray_count, 10)
    renderer.render(cam, env, state, rays=rays, watched_idx=0, show_rays=True, fps=60.0, hud_lines=["Test HUD"])
    renderer.render(cam, env, state, rays=None, watched_idx=3, show_rays=False)
    renderer.close()
    for x, y in zip(before, jax.tree.leaves(state)):
        np.testing.assert_array_equal(x, np.asarray(y))


def test_play_script_runs_headless():
    from scripts import play
    play.main(["--mode", "random", "--laser", "--max-frames", "15", "--map", "ctf_open"])
