"""Measure in-episode memory performance via per-capture lap times and wipe-on-capture control.

Runs two paired evaluations with identical maps, spawns, and RNG keys:
  - keep:        normal rollout (hidden state persists across captures until episode end)
  - wipe_on_cap: hidden state is zeroed immediately after each flag capture

Reports completion rate, mean captures, per-capture lap times (T1..Tk), in-episode speedup
(T1 / mean(T2..Tk)), and the causal memory gain (T2..Tk_wipe - T2..Tk_keep).

    uv run python scripts/eval_memory.py --policy runs/<run>
    uv run python scripts/eval_memory.py --policy runs/<run> --map stage4_deadends/s405_eval_labyrinth --episodes 256
    uv run python scripts/eval_memory.py --policy runs/<r1> runs/<r2> --map procedural --greedy --csv memory_eval.csv
"""
import argparse
import csv
import dataclasses
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jax
import jax.numpy as jnp
import numpy as np

from src.configs import compile_arena
from src.envs import CTFEnv
from src.envs.procedural import PROCEDURAL, build_procgen
from src.models import MultiCategorical
from src.training.policy import initial_hstate, load_policy, load_run

MAPS = ROOT / "configs" / "maps"


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate in-episode recurrent memory via capture lap times")
    ap.add_argument("--policy", nargs="+", required=True, help="one or more run folders (or snapshot folders)")
    ap.add_argument("--map", default=PROCEDURAL, help="map path/name under configs/maps/ or 'procedural' (default)")
    ap.add_argument("--episodes", type=int, default=256, help="parallel episodes per mode (default: 256)")
    ap.add_argument("--score-limit", type=int, default=None, help="override episode score_limit (default: from policy)")
    ap.add_argument("--max-steps", type=int, default=None, help="override episode max_steps (default: from policy)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--greedy", action="store_true", help="use mode actions instead of sampling")
    ap.add_argument("--csv", default=None, help="optional path to append/write summary CSV")
    return ap.parse_args(argv)


def resolve_map_path(map_arg: str) -> Path:
    p = Path(map_arg)
    if p.exists():
        return p
    if not p.suffix:
        cand = MAPS / f"{map_arg}.yaml"
        if cand.exists():
            return cand
    cand = MAPS / map_arg
    if cand.exists():
        return cand
    matches = list(MAPS.rglob(f"{p.stem}.yaml"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"map {map_arg!r} not found (tried path and {MAPS})")


def build_env(cfg, map_arg: str, score_limit: int | None, max_steps: int | None) -> CTFEnv:
    ep = dataclasses.replace(
        cfg.environment.episode,
        score_limit=score_limit if score_limit is not None else cfg.environment.episode.score_limit,
        max_steps=max_steps if max_steps is not None else cfg.environment.episode.max_steps,
    )
    cfg = dataclasses.replace(cfg, environment=dataclasses.replace(cfg.environment, episode=ep))
    if map_arg == PROCEDURAL:
        gen = build_procgen(cfg.environment.procedural, cfg.simulation.physics)
        return CTFEnv(cfg, gen.template, random_flip_y=False, procedural_ids=(0,))
    arena = compile_arena(resolve_map_path(map_arg), cfg.simulation.physics)
    return CTFEnv(cfg, arena, random_flip_y=False)


def evaluate_mode(policy, env: CTFEnv, num_episodes: int, score_limit: int, greedy: bool,
                  wipe_on_cap: bool, seed: int) -> dict:
    """Run num_episodes in parallel and return capture lap-time & completion stats."""
    E, N = num_episodes, env.num_agents
    max_steps = env.cfg.environment.episode.max_steps
    K = max(score_limit, 1)

    @jax.jit
    def run(params, key):
        k_reset, key = jax.random.split(key)
        obs, state = jax.vmap(lambda k: env.reset(k, map_id=0))(jax.random.split(k_reset, E))

        def body(carry, t):
            obs, state, hstate, reset, finished, cap_times, last_cap_t, caps, key = carry
            key, k_act, k_env = jax.random.split(key, 3)
            flat_obs = obs.reshape(E * N, -1)
            if policy.recurrent:
                next_h, logits, _ = policy.model.apply(params, hstate, (flat_obs[None], reset[None]))
                logits = logits[0]
            else:
                logits, _ = policy.model.apply(params, flat_obs)
                next_h = hstate
            dist = MultiCategorical(logits, env.action_dims)
            action = (dist.mode() if greedy else dist.sample(k_act)).reshape(E, N, -1)
            obs, state, _, term, trunc, info = jax.vmap(env.step)(jax.random.split(k_env, E), state, action)

            captured = jnp.any(info["events"].captured, axis=-1) & ~finished  # (E,)
            lap = (t + 1) - last_cap_t
            slot = jnp.minimum(caps, K - 1)
            # write lap time into cap_times[e, caps[e]] when capture happened within score_limit
            valid_cap = captured & (caps < K)
            idx = jnp.arange(E)
            cap_times = cap_times.at[idx, slot].set(jnp.where(valid_cap, lap.astype(jnp.float32), cap_times[idx, slot]))
            last_cap_t = jnp.where(captured, t + 1, last_cap_t)
            caps = jnp.where(captured, caps + 1, caps)

            done = term | trunc
            finished = finished | done
            next_reset = jnp.repeat(done | (captured if wipe_on_cap else jnp.zeros(E, bool)), N)
            return (obs, state, next_h, next_reset, finished, cap_times, last_cap_t, caps, key), None

        init = (
            obs,
            state,
            initial_hstate(policy, E * N),
            jnp.ones(E * N, bool),
            jnp.zeros(E, bool),
            jnp.full((E, K), jnp.nan, jnp.float32),
            jnp.zeros(E, jnp.int32),
            jnp.zeros(E, jnp.int32),
            key,
        )
        (_, _, _, _, _, cap_times, _, caps, _), _ = jax.lax.scan(body, init, jnp.arange(max_steps))
        return cap_times, caps

    cap_times, caps = run(policy.params, jax.random.key(seed))
    cap_times = np.asarray(cap_times)
    caps = np.asarray(caps)

    laps = []
    for k in range(K):
        vals = cap_times[:, k]
        valid = vals[~np.isnan(vals)]
        laps.append(float(valid.mean()) if len(valid) else float("nan"))
    later = cap_times[:, 1:].reshape(-1) if K > 1 else np.array([], dtype=np.float32)
    later = later[~np.isnan(later)]
    t1 = laps[0]
    t_later = float(later.mean()) if len(later) else float("nan")
    speedup = (t1 / t_later) if (K > 1 and np.isfinite(t1) and np.isfinite(t_later) and t_later > 0) else float("nan")

    return {
        "completion": float(np.mean(caps >= score_limit)),
        "mean_caps": float(np.mean(caps)),
        "laps": laps,
        "t1": t1,
        "t_later": t_later,
        "speedup": speedup,
    }


def main(argv=None):
    args = parse_args(argv)
    rows = []
    print(f"map={args.map} | episodes={args.episodes} | greedy={args.greedy} | seed={args.seed}")
    print("-" * 100)

    for pol_path in args.policy:
        t0 = time.perf_counter()
        tmp_cfg, _ = load_run(pol_path)  # read metadata first to build env with true obs_size
        env = build_env(tmp_cfg, args.map, args.score_limit, args.max_steps)
        policy = load_policy(pol_path, env.obs_size)
        sl = env.cfg.environment.episode.score_limit
        if sl is None:
            raise SystemExit(f"{pol_path}: score_limit is null; pass --score-limit N")
        dt_step = 1.0 / (policy.cfg.simulation.physics.tick_hz / policy.cfg.environment.episode.action_repeat)

        keep = evaluate_mode(policy, env, args.episodes, sl, args.greedy, wipe_on_cap=False, seed=args.seed)
        if policy.recurrent:
            wipe = evaluate_mode(policy, env, args.episodes, sl, args.greedy, wipe_on_cap=True, seed=args.seed)
        else:
            wipe = keep

        mem_gain_steps = wipe["t_later"] - keep["t_later"]
        mem_gain_s = mem_gain_steps * dt_step
        comp_gain = keep["completion"] - wipe["completion"]
        elapsed = time.perf_counter() - t0

        kind = policy.cfg.train.model.kind
        hid = policy.cfg.train.model.hidden
        name = Path(pol_path).name
        laps_keep = " ".join(f"T{i+1}={v:5.1f}" for i, v in enumerate(keep["laps"]))
        laps_wipe = " ".join(f"T{i+1}={v:5.1f}" for i, v in enumerate(wipe["laps"]))
        print(f"{name} ({kind}-{hid}, step={policy.meta.get('env_steps', 0):,}) [{elapsed:.1f}s]")
        print(f"  keep: comp={keep['completion']:.3f} caps={keep['mean_caps']:.2f} | {laps_keep} | speedup={keep['speedup']:.3f}x")
        if policy.recurrent:
            print(f"  wipe: comp={wipe['completion']:.3f} caps={wipe['mean_caps']:.2f} | {laps_wipe} | speedup={wipe['speedup']:.3f}x")
            print(f"  -> causal memory gain (T2+ wipe - keep): {mem_gain_steps:+.1f} steps ({mem_gain_s:+.2f} s) | comp delta: {comp_gain:+.3f}")
        else:
            print("  (non-recurrent model: keep == wipe, memory gain = 0.0)")
        print()

        row = {
            "policy": name,
            "kind": kind,
            "hidden": hid,
            "env_steps": policy.meta.get("env_steps", 0),
            "map": args.map,
            "episodes": args.episodes,
            "greedy": args.greedy,
            "keep_comp": keep["completion"],
            "keep_mean_caps": keep["mean_caps"],
            "keep_t1": keep["t1"],
            "keep_t_later": keep["t_later"],
            "keep_speedup": keep["speedup"],
            "wipe_comp": wipe["completion"],
            "wipe_mean_caps": wipe["mean_caps"],
            "wipe_t1": wipe["t1"],
            "wipe_t_later": wipe["t_later"],
            "wipe_speedup": wipe["speedup"],
            "mem_gain_steps": mem_gain_steps,
            "mem_gain_s": mem_gain_s,
            "comp_gain": comp_gain,
        }
        rows.append(row)

    if args.csv and rows:
        out = Path(args.csv)
        write_header = not out.exists()
        with open(out, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if write_header:
                w.writeheader()
            w.writerows(rows)
        print(f"Appended {len(rows)} row(s) to {out}")


if __name__ == "__main__":
    main()
