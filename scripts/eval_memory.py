"""Measure in-episode memory performance via per-capture lap times and wipe-on-capture control.

Runs two paired evaluations with identical maps, spawns, and RNG keys:
  - keep:        normal rollout (hidden state persists across captures until episode end)
  - wipe_on_cap: hidden state is zeroed immediately after each flag capture

Reports completion rate, mean captures, per-capture lap times (T1..Tk), in-episode speedup
(T1 / mean(T2..Tk)), and the causal memory gain (T2..Tk_wipe - T2..Tk_keep).

    uv run python scripts/eval_memory.py --policy runs/<run> --map all
    uv run python scripts/eval_memory.py --policy runs/<run> --map eval --episodes 256
    uv run python scripts/eval_memory.py --policy runs/<run> --map stage4_deadends/s405_eval_labyrinth procedural
    uv run python scripts/eval_memory.py --policy runs/<r1> runs/<r2> --map all --greedy --csv memory_eval.csv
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
    ap.add_argument("--map", nargs="+", default=["all"],
                    help="one or more map paths/names, 'procedural', 'eval' (all *_eval_* + stage5_dynamic + procedural), or 'all' (default)")
    ap.add_argument("--episodes", type=int, default=256, help="parallel episodes per mode (default: 256)")
    ap.add_argument("--score-limit", type=int, default=None, help="override episode score_limit (default: from policy)")
    ap.add_argument("--max-steps", type=int, default=None, help="override episode max_steps (default: from policy)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--greedy", action="store_true", help="use mode actions instead of sampling")
    ap.add_argument("--csv", default=None, help="optional path to write summary CSV")
    ap.add_argument("--laps-csv", default=None, help="optional path to write raw per-episode T1..Tk CSV (defaults to <csv>_laps.csv when --csv is set)")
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

    laps_med = []
    for k in range(K):
        vals = cap_times[:, k]
        valid = vals[np.isfinite(vals)]
        laps_med.append(float(np.median(valid)) if len(valid) else float("nan"))
    later = cap_times[:, 1:].reshape(-1) if K > 1 else np.array([], dtype=np.float32)
    later = later[np.isfinite(later)]
    t1_med = laps_med[0]
    t_later_med = float(np.median(later)) if len(later) else float("nan")
    speedup = (t1_med / t_later_med) if (K > 1 and np.isfinite(t1_med) and np.isfinite(t_later_med) and t_later_med > 0) else float("nan")

    # Total episode steps capped at max_steps for unfinished episodes (eliminates survivorship bias)
    total_time = np.where(caps >= score_limit, np.nansum(cap_times, axis=1), float(max_steps))

    return {
        "completion": float(np.mean(caps >= score_limit)),
        "mean_caps": float(np.mean(caps)),
        "laps_med": laps_med,
        "t1_med": t1_med,
        "t_later_med": t_later_med,
        "speedup": speedup,
        "total_med": float(np.median(total_time)),
        "cap_times": cap_times,
        "caps": caps,
    }


def resolve_maps(map_args: list[str]) -> list[str]:
    """Expand special map keywords ('all', 'eval') into an ordered list of map identifiers."""
    out: list[str] = []
    for arg in map_args:
        if arg == "all":
            found = sorted(p.relative_to(MAPS).with_suffix("").as_posix() for p in MAPS.rglob("*.yaml"))
            out.extend(found)
            out.append(PROCEDURAL)
        elif arg == "eval":
            evals = sorted(p.relative_to(MAPS).with_suffix("").as_posix() for p in MAPS.rglob("*eval*.yaml"))
            dyn = sorted(p.relative_to(MAPS).with_suffix("").as_posix() for p in (MAPS / "stage5_dynamic").glob("*.yaml"))
            out.extend(evals + dyn + [PROCEDURAL])
        else:
            out.append(arg)
    return list(dict.fromkeys(out))


def _nanmean(vals) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if len(arr) else float("nan")


def main(argv=None):
    args = parse_args(argv)
    map_list = resolve_maps(args.map)
    laps_csv_path = args.laps_csv
    if laps_csv_path is None and args.csv is not None:
        cp = Path(args.csv)
        laps_csv_path = str(cp.with_name(f"{cp.stem}_laps{cp.suffix}"))
    rows = []
    lap_rows = []
    print(f"maps={len(map_list)} | episodes={args.episodes}/map | greedy={args.greedy} | seed={args.seed}")
    print("=" * 124)

    for pol_path in args.policy:
        t0 = time.perf_counter()
        tmp_cfg, _ = load_run(pol_path)  # read metadata first to build env with true obs_size
        sl = args.score_limit if args.score_limit is not None else tmp_cfg.environment.episode.score_limit
        if sl is None:
            raise SystemExit(f"{pol_path}: score_limit is null; pass --score-limit N")
        policy = None
        pol_rows = []
        name = Path(pol_path).name

        for map_id in map_list:
            env = build_env(tmp_cfg, map_id, args.score_limit, args.max_steps)
            if policy is None:
                policy = load_policy(pol_path, env.obs_size)
                dt_step = 1.0 / (policy.cfg.simulation.physics.tick_hz / policy.cfg.environment.episode.action_repeat)
                kind = policy.cfg.train.model.kind
                hid = policy.cfg.train.model.hidden
                print(f"{name} ({kind}-{hid}, step={policy.meta.get('env_steps', 0):,})  [median steps, paired wipe-keep]")
                print("-" * 124)

            keep = evaluate_mode(policy, env, args.episodes, sl, args.greedy, wipe_on_cap=False, seed=args.seed)
            wipe = (evaluate_mode(policy, env, args.episodes, sl, args.greedy, wipe_on_cap=True, seed=args.seed)
                    if policy.recurrent else keep)

            # Paired median gain on T2..Tk where BOTH keep and wipe completed that exact lap (no survivorship bias)
            if sl > 1:
                kt = keep["cap_times"][:, 1:]
                wt = wipe["cap_times"][:, 1:]
                both = np.isfinite(kt) & np.isfinite(wt)
                paired_diffs = (wt - kt)[both]
                paired_gain_med = float(np.median(paired_diffs)) if len(paired_diffs) else float("nan")
                paired_n = int(both.sum())
            else:
                paired_gain_med, paired_n = float("nan"), 0

            paired_gain_s = paired_gain_med * dt_step
            comp_gain = keep["completion"] - wipe["completion"]
            total_gain = wipe["total_med"] - keep["total_med"]  # capped at max_steps

            if laps_csv_path is not None:
                for mode_name, res in (("keep", keep), ("wipe", wipe) if policy.recurrent else ()):
                    for e in range(args.episodes):
                        lr = {
                            "policy": name,
                            "kind": kind,
                            "hidden": hid,
                            "map": map_id,
                            "mode": mode_name,
                            "episode": e,
                            "caps": int(res["caps"][e]),
                            "completed": int(res["caps"][e] >= sl),
                        }
                        for k in range(sl):
                            v = res["cap_times"][e, k]
                            lr[f"T{k+1}"] = float(v) if np.isfinite(v) else ""
                        lap_rows.append(lr)

            short = Path(map_id).name
            laps_str = " ".join(f"T{i+1}={v:5.0f}" if np.isfinite(v) else f"T{i+1}=  nan" for i, v in enumerate(keep["laps_med"]))
            print(f"  {short:22s} | comp={keep['completion']:.2f} (w={wipe['completion']:.2f}, d={comp_gain:+.2f}) "
                  f"| {laps_str} ({keep['speedup']:.2f}x) | pair={paired_gain_med:+5.1f} ({paired_gain_s:+.2f}s, n={paired_n})")

            row = {
                "policy": name,
                "kind": kind,
                "hidden": hid,
                "env_steps": policy.meta.get("env_steps", 0),
                "map": map_id,
                "episodes": args.episodes,
                "greedy": args.greedy,
                "keep_comp": keep["completion"],
                "wipe_comp": wipe["completion"],
                "comp_gain": comp_gain,
                "keep_mean_caps": keep["mean_caps"],
                "wipe_mean_caps": wipe["mean_caps"],
                **{f"keep_T{i+1}_med": keep["laps_med"][i] for i in range(sl)},
                **{f"wipe_T{i+1}_med": wipe["laps_med"][i] for i in range(sl)},
                "keep_t_later_med": keep["t_later_med"],
                "wipe_t_later_med": wipe["t_later_med"],
                "keep_speedup": keep["speedup"],
                "wipe_speedup": wipe["speedup"],
                "paired_gain_med_steps": paired_gain_med,
                "paired_gain_med_s": paired_gain_s,
                "paired_n": paired_n,
                "keep_total_med": keep["total_med"],
                "wipe_total_med": wipe["total_med"],
                "total_gain_steps": total_gain,
            }
            pol_rows.append(row)
            rows.append(row)

        elapsed = time.perf_counter() - t0
        if len(pol_rows) > 1:
            skip = {"policy", "kind", "hidden", "env_steps", "map", "episodes", "greedy", "paired_n"}
            avg_keys = [k for k in pol_rows[0] if k not in skip]
            avg = {
                "policy": name,
                "kind": kind,
                "hidden": hid,
                "env_steps": policy.meta.get("env_steps", 0),
                "map": "AVERAGE",
                "episodes": args.episodes,
                "greedy": args.greedy,
                "paired_n": sum(r["paired_n"] for r in pol_rows),
                **{k: _nanmean([r[k] for r in pol_rows]) for k in avg_keys},
            }
            rows.append(avg)
            laps_avg = " ".join(
                f"T{i+1}={avg[f'keep_T{i+1}_med']:5.0f}" if np.isfinite(avg[f'keep_T{i+1}_med']) else f"T{i+1}=  nan"
                for i in range(sl)
            )
            print("-" * 124)
            print(f"  {'AVERAGE (' + str(len(pol_rows)) + ' maps)':22s} | comp={avg['keep_comp']:.2f} (w={avg['wipe_comp']:.2f}, d={avg['comp_gain']:+.2f}) "
                  f"| {laps_avg} ({avg['keep_speedup']:.2f}x) | pair={avg['paired_gain_med_steps']:+5.1f} ({avg['paired_gain_med_s']:+.2f}s, n={avg['paired_n']})  [{elapsed:.1f}s]")
        else:
            print(f"  [{elapsed:.1f}s]")
        print()

    if args.csv and rows:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        write_header = not out.exists()
        with open(out, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if write_header:
                w.writeheader()
            w.writerows(rows)
        print(f"Saved summary CSV ({len(rows)} rows) -> {out}")

    if laps_csv_path and lap_rows:
        lout = Path(laps_csv_path)
        lout.parent.mkdir(parents=True, exist_ok=True)
        write_header = not lout.exists()
        with open(lout, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(lap_rows[0].keys()))
            if write_header:
                w.writeheader()
            w.writerows(lap_rows)
        print(f"Saved raw per-episode laps CSV ({len(lap_rows)} rows) -> {lout}")


if __name__ == "__main__":
    main()
