"""Interactive 60 FPS CTF viewer and human/random testbed (main's play.py on top of CTFEnv).

    uv run python scripts/play.py --map ctf_pillars --mode human
    uv run python scripts/play.py --mode random --laser --team-size 3
    uv run python scripts/play.py --exp f2_1v0_mlp --map ctf_open

Controls: W/S forward/back, A/D strafe, Q/E or arrows turn, Space fire (with --laser),
Tab next agent, C follow, F1 rays, F2 reset, mouse wheel zoom, right-drag pan, Esc quit.
"""
import argparse
import dataclasses
import os
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # leave GPU memory for others

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jax
import jax.numpy as jnp
import numpy as np
import pygame

from src.configs import compile_arena, load_all
from src.envs import CTFEnv
from src.rendering import Camera, PygameRenderer, rays_from_obs


def keyboard_action() -> list[int]:
    """Keys -> [move, strafe, turn, fire] (SIM_CONTRACT action layout)."""
    k = pygame.key.get_pressed()
    move = 1 if k[pygame.K_w] else 2 if k[pygame.K_s] else 0
    strafe = 1 if k[pygame.K_a] else 2 if k[pygame.K_d] else 0
    turn = 1 if (k[pygame.K_q] or k[pygame.K_LEFT]) else 2 if (k[pygame.K_e] or k[pygame.K_RIGHT]) else 0
    fire = 1 if k[pygame.K_SPACE] else 0
    return [move, strafe, turn, fire]


def make_configs(cfg, team_size: int, laser: bool):
    """Viewer variant of the configs: 1 physics tick per frame for smooth 60 FPS motion.

    Decisions are still taken every `action_repeat` frames (10 Hz) by the loop below.
    """
    ep = cfg.environment.episode
    episode = dataclasses.replace(ep, team_size=team_size, action_repeat=1, max_steps=ep.max_steps * ep.action_repeat)
    tagger = dataclasses.replace(cfg.agent.tagger, enabled=laser or cfg.agent.tagger.enabled)
    return dataclasses.replace(
        cfg,
        agent=dataclasses.replace(cfg.agent, tagger=tagger),
        environment=dataclasses.replace(cfg.environment, episode=episode),
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="DECO-SWARM v2 Interactive CTF Viewer")
    parser.add_argument("--mode", choices=["human", "random"], default="human")
    parser.add_argument("--map", default="ctf_pillars", help="name of a file in configs/maps/")
    parser.add_argument("--team-size", type=int, default=None, choices=[1, 2, 3, 4, 5],
                        help="default: environment.episode.team_size")
    parser.add_argument("--agent", type=int, default=0, help="controlled/watched agent index")
    parser.add_argument("--laser", action="store_true", help="enable the laser even if the config disables it")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0, help="0 = run until closed")
    parser.add_argument("--exp", default=None, help="experiment in configs/experiments/ (overrides base configs)")
    args = parser.parse_args(argv)

    base_cfg = load_all(ROOT / "configs", experiment=args.exp)
    team_size = args.team_size or base_cfg.environment.episode.team_size
    cfg = make_configs(base_cfg, team_size, args.laser)
    arena = compile_arena(ROOT / "configs" / "maps" / f"{args.map}.yaml", cfg.simulation.physics)
    env = CTFEnv(cfg, arena)
    step = jax.jit(env.step)
    reset = jax.jit(env.reset)
    decision_every = base_cfg.environment.episode.action_repeat
    tick_hz = cfg.simulation.physics.tick_hz
    n = env.num_agents
    watched = max(0, min(n - 1, args.agent))

    key = jax.random.key(args.seed)
    key, k = jax.random.split(key)
    obs, state = reset(k)

    sc, cam = cfg.render.screen, cfg.render.camera
    renderer = PygameRenderer(sc.width_px, sc.height_px, sc.title)
    camera = Camera(sc.width_px, sc.height_px, x=float(arena.size[0]) / 2, y=float(arena.size[1]) / 2,
                    zoom=cam.default_zoom, min_zoom=cam.min_zoom, max_zoom=cam.max_zoom,
                    pixels_per_meter=cam.pixels_per_meter)

    clock = pygame.time.Clock()
    rng = np.random.default_rng(args.seed)
    show_rays, follow, dragging = True, False, False
    frame = 0
    actions = np.zeros((n, 4), np.int32)

    running = True
    while running:
        clock.tick(sc.fps)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_F1:
                    show_rays = not show_rays
                elif event.key == pygame.K_F2:
                    key, k = jax.random.split(key)
                    obs, state = reset(k)
                elif event.key == pygame.K_c:
                    follow = not follow
                elif event.key == pygame.K_TAB:
                    watched = (watched + 1) % n
            elif event.type == pygame.MOUSEWHEEL:
                camera.adjust_zoom(1.1 if event.y > 0 else 0.9)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
                dragging = True
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 3:
                dragging = False
            elif event.type == pygame.MOUSEMOTION and dragging:
                camera.pan(event.rel[0], event.rel[1])

        if frame % decision_every == 0:   # 10 Hz decisions, 60 Hz physics
            if args.mode == "random":
                actions = rng.integers(0, env.action_dims, size=(n, 4)).astype(np.int32)
            else:
                actions = np.zeros((n, 4), np.int32)
                actions[watched] = keyboard_action()

        key, k = jax.random.split(key)
        obs, state, _, term, trunc, info = step(k, state, jnp.asarray(actions))
        frame += 1
        if bool(info["events"].captured.any()):
            print("capture! score", info["score"].tolist())
        if bool(term) or bool(trunc):   # the env has already started a new match
            print("match over (" + ("score limit" if bool(term) else "time limit") + "), final score",
                  info["score"].tolist())

        if follow:
            camera.follow(np.asarray(state.pos[watched]), smoothing=0.1)

        team = "RED" if int(env.team[watched]) == 0 else "BLUE"
        secs = int(state.step) / tick_hz
        hud = [
            f"Mode: {args.mode} | Agent: {env.agents[watched]} ({team}) | Laser: {'ON' if cfg.agent.tagger.enabled else 'OFF'}",
            f"Time: {secs:5.1f}s / {cfg.environment.episode.max_steps / tick_hz:.0f}s"
            f" | Follow(C): {'ON' if follow else 'OFF'} | Rays(F1): {'ON' if show_rays else 'OFF'}",
            "Controls: WASD Move | QE Turn | Space Tag | Tab Agent | F2 Reset | Wheel Zoom | RMB Pan",
        ]
        renderer.render(camera, env, state, rays=rays_from_obs(obs, env), watched_idx=watched,
                        show_rays=show_rays, fps=clock.get_fps(), hud_lines=hud)
        if args.max_frames and frame >= args.max_frames:
            running = False

    renderer.close()


if __name__ == "__main__":
    main()
