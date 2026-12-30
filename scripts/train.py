"""Train a policy with PPO. One chunk = train.log.updates_per_chunk updates in one jit call;
after each chunk: log (TensorBoard + metrics.csv), evaluate held-out maps, maybe advance the
curriculum stage, checkpoint, console line. curves.png (+ curriculum.png) at the end.

    uv run python scripts/train.py --exp f2_1v0_mlp --map ctf_open                  # one map
    uv run python scripts/train.py --exp f2_1v0_curriculum --curriculum nav_1v0     # map curriculum
    uv run python scripts/train.py --resume runs/<run>                              # continue from checkpoint
    uv run python scripts/train.py --exp f2_1v0_gru --init-from runs/<run>          # fine-tune into new run
    uv run tensorboard --logdir runs/                                               # live curves
Snapshots (train.log.snapshot_every) land in runs/<run>/snapshots/step_<N>M; any of them works with
play.py --policy and --init-from like the run folder itself (--resume always continues from ckpt/).
"""
import argparse
import math
import sys
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2") # disable warnings

import jax
import numpy as np
import yaml

from src.configs import load_all
from src.envs import CTFEnv
from src.training.checkpoint import load_checkpoint, load_meta, save_checkpoint
from src.training.curriculum import (compile_maps, curriculum_from_dict, load_curriculum, make_evaluator,
                                     procedural_ids, set_map_probs, short_name, single_map)
from src.training.policy import load_policy
from src.training.ppo import make_train
from src.training.run_log import MetricLogger, load_run_config, make_run_dir, plot_metrics

MAPS = ROOT / "configs" / "maps"


def parse_args(argv=None) -> argparse.Namespace:
    """Parse and validate training CLI arguments."""
    ap = argparse.ArgumentParser(description="DECO-SWARM PPO training")
    ap.add_argument("--exp", help="experiment in configs/experiments/ (new run)")
    ap.add_argument("--map", help="file in configs/maps/ without .yaml (new single-map run, default ctf_open)")
    ap.add_argument("--curriculum", help="file in configs/curricula/ without .yaml (new curriculum run)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", help="run folder to continue (config, maps, stage and seed come from it)")
    ap.add_argument("--init-from", help="run folder to initialize weights from for a new fine-tune run")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--max-chunks", type=int, default=0, help="stop after this many chunks (0 = until the end)")
    args = ap.parse_args(argv)
    if bool(args.exp) == bool(args.resume):
        ap.error("give exactly one of --exp (new run) or --resume (continue a run)")
    if args.map and args.curriculum:
        ap.error("give --map or --curriculum, not both")
    if args.resume and args.init_from:
        ap.error("cannot combine --resume and --init-from")
    return args


def setup_run(args: argparse.Namespace):
    """Load configs/curriculum, create/restore run_dir, build env, trainer, and initial runner."""
    stage, stage_chunks = 0, 0
    if args.resume:
        run_dir = Path(args.resume)
        cfg = load_run_config(run_dir)
        meta = load_meta(run_dir / "ckpt")
        exp, seed = meta["exp"], meta["seed"]
        curr = curriculum_from_dict(meta["curriculum"]) if "curriculum" in meta else single_map(meta["map"])
        stage = meta.get("stage", 0)
        stage_chunks = meta.get("stage_chunks", 0)
    else:
        exp, seed = args.exp, args.seed
        cfg = load_all(ROOT / "configs", experiment=exp)
        curr = (load_curriculum(ROOT / "configs" / "curricula" / f"{args.curriculum}.yaml") if args.curriculum
                else single_map(args.map or "ctf_open"))
        run_dir = make_run_dir(args.runs_dir, exp, cfg)
        (run_dir / "curriculum.yaml").write_text(yaml.safe_dump(curr.to_dict(), sort_keys=False))

    env = CTFEnv(cfg, compile_maps(curr, MAPS, cfg.simulation.physics, cfg.environment.procedural),
                 map_probs=curr.probs(stage), random_flip_y=True, procedural_ids=procedural_ids(curr))
    trainer = make_train(cfg.train, env)
    runner = trainer.init(jax.random.key(seed))
    update = 0
    if args.resume:
        runner, meta = load_checkpoint(run_dir / "ckpt", runner)
        update = meta["update"]
    elif args.init_from:
        src = load_policy(args.init_from, env.obs_size)
        if src.cfg.train.model.kind != cfg.train.model.kind or src.cfg.train.model.hidden != cfg.train.model.hidden:
            raise SystemExit(f"--init-from model mismatch: source is {src.cfg.train.model}, current is {cfg.train.model}")
        runner = runner._replace(train_state=runner.train_state.replace(params=src.params))
        print(f"fine-tuning from {args.init_from} (update {src.meta['update']}, {src.meta['env_steps']:,} steps)")
    runner = set_map_probs(runner, curr.probs(stage))
    return cfg, curr, run_dir, env, trainer, runner, exp, seed, update, stage, stage_chunks


def log_chunk(logger: MetricLogger, metrics: dict, update: int, per_chunk: int, steps_per_update: int,
              sps: float, stage: int) -> None:
    """Write per-update scalar metrics for a completed chunk."""
    for i in range(per_chunk):
        row = {k: v[i] for k, v in metrics.items()}
        row["sps"], row["stage"] = sps, stage
        logger.log((update + i + 1) * steps_per_update, row)


def eval_and_advance(curr, curr_logger: MetricLogger, evaluate, eval_key, eval_maps, runner, metrics: dict,
                     map_eps, map_succ, stage: int, stage_chunks: int, update: int, total_chunks: int,
                     per_chunk: int, env_steps: int, sps: float):
    """Evaluate held-out maps, log curriculum progress, advance stage if ready, and print summary."""
    recent = slice(per_chunk // 2, None)
    eps, succ = map_eps[recent].sum(0), map_succ[recent].sum(0)
    stage_rate, stage_eps = curr.stage_success(stage, eps, succ)
    eval_rates = {}
    if evaluate is not None:
        eval_key, k = jax.random.split(eval_key)
        eval_rates = dict(zip(eval_maps, np.asarray(evaluate(runner.train_state.params, k)).tolist()))

    row = {"stage": stage, "stage_success": stage_rate}
    row.update({f"train/{short_name(m)}": (succ[i] / eps[i] if eps[i] else math.nan)
                for i, m in enumerate(curr.maps) if m not in eval_maps})
    row.update({f"eval/{short_name(m)}": r for m, r in eval_rates.items()})
    curr_logger.log(env_steps, row)

    stage_chunks += 1
    advanced = curr.ready_to_advance(stage, stage_rate, stage_eps, eval_rates, stage_chunks)
    forced = advanced and not curr.ready_to_advance(stage, stage_rate, stage_eps, eval_rates)
    if advanced:
        stage, stage_chunks = stage + 1, 0
        runner = set_map_probs(runner, curr.probs(stage))

    ended = metrics["episodes"] > 0
    last = lambda k: float(metrics[k][ended][-1]) if ended.any() else float("nan")
    evals = " ".join(f"{short_name(m)} {r:.2f}" for m, r in eval_rates.items())
    print(f"[{update // per_chunk:>4}/{total_chunks}] steps {env_steps / 1e6:7.2f}M | "
          f"stage {stage if not advanced else stage - 1} {stage_rate:5.2f} | "
          f"success {last('success_rate'):5.2f} | return {last('return'):7.2f} | "
          f"ep_len {last('ep_len'):6.1f} | entropy {float(metrics['entropy'][-1]):5.2f} | "
          f"kl {float(metrics['approx_kl'][-1]):.4f} | {sps / 1e3:6.1f}k SPS"
          + (f" | eval {evals}" if evals else ""))
    if advanced:
        why = " (time limit, gate not met)" if forced else ""
        print(f">>> stage {stage}: {curr.stages[stage].name}{why} ({', '.join(map(short_name, curr.stages[stage].train))})")

    return runner, eval_key, stage, stage_chunks


def finalize_run(logger: MetricLogger, curr_logger: MetricLogger, run_dir: Path, curr, eval_maps) -> None:
    """Close loggers and render summary plots."""
    logger.close()
    curr_logger.close()
    if (run_dir / "metrics.csv").exists():
        print("curves:", plot_metrics(run_dir / "metrics.csv"))
    if len(curr.stages) > 1 and (run_dir / "curriculum.csv").exists():
        keys = ["stage", "stage_success", *[f"train/{short_name(m)}" for m in curr.maps if m not in eval_maps],
                *[f"eval/{short_name(m)}" for m in eval_maps]]
        print("curriculum:", plot_metrics(run_dir / "curriculum.csv", run_dir / "curriculum.png", keys=keys))


def snapshot_mark(env_steps: int, chunk_steps: int, every: int) -> int:
    """The multiple of `every` crossed by the chunk that ended at env_steps, else 0 (also when every = 0)."""
    if every <= 0 or env_steps // every == (env_steps - chunk_steps) // every:
        return 0
    return env_steps // every * every


def main(argv=None):
    args = parse_args(argv)
    cfg, curr, run_dir, env, trainer, runner, exp, seed, update, stage, stage_chunks = setup_run(args)

    eval_maps = curr.eval_maps
    evaluate = (
        make_evaluator(env, trainer.act_step, trainer.initial_hstate, curr.ids(eval_maps), curr.eval_envs)
        if eval_maps else None
    )
    eval_key = jax.random.key(seed + 1_000_003)

    ppo, per_chunk = cfg.train.ppo, cfg.train.log.updates_per_chunk
    steps_per_update = ppo.num_envs * ppo.num_steps
    total_chunks = math.ceil(trainer.num_updates / per_chunk)
    logger, curr_logger = MetricLogger(run_dir), MetricLogger(run_dir, "curriculum.csv")
    print(f"run: {run_dir}\nexp={exp} seed={seed} | {trainer.num_updates} updates "
          f"= {total_chunks} chunks x {per_chunk} | {steps_per_update} env steps per update")
    print(f"stages: {' -> '.join(s.name for s in curr.stages)} | now: {stage} ({curr.stages[stage].name})")

    chunks_done = 0
    try:
        while update < trainer.num_updates:
            t0 = time.time()
            runner, metrics = trainer.train_chunk(runner)
            metrics = jax.device_get(metrics)
            sps = per_chunk * steps_per_update / (time.time() - t0)
            map_eps, map_succ = metrics.pop("map_episodes"), metrics.pop("map_successes")
            log_chunk(logger, metrics, update, per_chunk, steps_per_update, sps, stage)
            update += per_chunk
            env_steps = update * steps_per_update

            runner, eval_key, stage, stage_chunks = eval_and_advance(
                curr, curr_logger, evaluate, eval_key, eval_maps, runner, metrics,
                map_eps, map_succ, stage, stage_chunks, update, total_chunks, per_chunk, env_steps, sps,
            )
            ckpt_kw = dict(update=update, env_steps=env_steps, cfg=cfg,
                           extra={"exp": exp, "map": curr.stages[stage].train[0], "seed": seed,
                                  "curriculum": curr.to_dict(), "stage": stage, "stage_chunks": stage_chunks})
            save_checkpoint(run_dir / "ckpt", runner, **ckpt_kw)
            mark = snapshot_mark(env_steps, per_chunk * steps_per_update, cfg.train.log.snapshot_every)
            if mark: # this chunk crossed a multiple of snapshot_every: keep a copy (same format as ckpt/)
                save_checkpoint(run_dir / "snapshots" / f"step_{mark / 1e6:g}M", runner, **ckpt_kw)
            chunks_done += 1
            if args.max_chunks and chunks_done >= args.max_chunks:
                break
    except KeyboardInterrupt:
        print("interrupted: the last finished chunk is checkpointed, continue with --resume")
    finally:
        finalize_run(logger, curr_logger, run_dir, curr, eval_maps)


if __name__ == "__main__":
    main()
