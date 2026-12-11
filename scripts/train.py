"""Train a policy with PPO. One chunk = train.log.updates_per_chunk updates in one jit call;
after each chunk: log (TensorBoard + metrics.csv), checkpoint, console line. curves.png at the end.

    uv run python scripts/train.py --exp f2_1v0_mlp --map ctf_open
    uv run python scripts/train.py --resume runs/<run>            # continue from the last checkpoint
    uv run tensorboard --logdir runs/                             # live curves
"""
import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jax
import numpy as np

from src.configs import compile_arena, load_all
from src.envs import CTFEnv
from src.training.checkpoint import load_checkpoint, load_meta, save_checkpoint
from src.training.ppo import make_train
from src.training.run_log import MetricLogger, load_run_config, make_run_dir, plot_metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description="DECO-SWARM PPO training")
    ap.add_argument("--exp", help="experiment in configs/experiments/ (new run)")
    ap.add_argument("--map", default="ctf_open", help="file in configs/maps/ without .yaml (new run)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", help="run folder to continue (config, map and seed come from it)")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--max-chunks", type=int, default=0, help="stop after this many chunks (0 = until the end)")
    args = ap.parse_args(argv)
    if bool(args.exp) == bool(args.resume):
        ap.error("give exactly one of --exp (new run) or --resume (continue a run)")

    if args.resume:
        run_dir = Path(args.resume)
        cfg = load_run_config(run_dir)                       # the run's own config, not today's files
        meta = load_meta(run_dir / "ckpt")
        exp, map_name, seed = meta["exp"], meta["map"], meta["seed"]
    else:
        exp, map_name, seed = args.exp, args.map, args.seed
        cfg = load_all(ROOT / "configs", experiment=exp)
        run_dir = make_run_dir(args.runs_dir, exp, cfg)

    arena = compile_arena(ROOT / "configs" / "maps" / f"{map_name}.yaml", cfg.simulation.physics)
    trainer = make_train(cfg.train, CTFEnv(cfg, arena))
    runner = trainer.init(jax.random.key(seed))
    update = 0
    if args.resume:
        runner, meta = load_checkpoint(run_dir / "ckpt", runner)
        update = meta["update"]

    ppo, per_chunk = cfg.train.ppo, cfg.train.log.updates_per_chunk
    steps_per_update = ppo.num_envs * ppo.num_steps
    total_chunks = math.ceil(trainer.num_updates / per_chunk)
    logger = MetricLogger(run_dir)
    print(f"run: {run_dir}\nexp={exp} map={map_name} seed={seed} | {trainer.num_updates} updates "
          f"= {total_chunks} chunks x {per_chunk} | {steps_per_update} env steps per update")

    chunks_done = 0
    try:
        while update < trainer.num_updates:
            t0 = time.time()
            runner, metrics = trainer.train_chunk(runner)
            metrics = jax.device_get(metrics)                # waits for the GPU; dict of (per_chunk,) arrays
            dt = time.time() - t0
            sps = per_chunk * steps_per_update / dt          # first chunk includes compile time
            for i in range(per_chunk):
                row = {k: v[i] for k, v in metrics.items()}
                row["sps"] = sps
                logger.log((update + i + 1) * steps_per_update, row)
            update += per_chunk
            env_steps = update * steps_per_update
            save_checkpoint(run_dir / "ckpt", runner, update=update, env_steps=env_steps, cfg=cfg,
                            extra={"exp": exp, "map": map_name, "seed": seed})

            ended = metrics["episodes"] > 0
            last = lambda k: float(metrics[k][ended][-1]) if ended.any() else float("nan")
            print(f"[{update // per_chunk:>4}/{total_chunks}] steps {env_steps / 1e6:7.2f}M | "
                  f"success {last('success_rate'):5.2f} | return {last('return'):7.2f} | "
                  f"ep_len {last('ep_len'):6.1f} | entropy {float(metrics['entropy'][-1]):5.2f} | "
                  f"kl {float(metrics['approx_kl'][-1]):.4f} | {sps / 1e3:6.1f}k SPS")
            chunks_done += 1
            if args.max_chunks and chunks_done >= args.max_chunks:
                break
    except KeyboardInterrupt:
        print("interrupted: the last finished chunk is checkpointed, continue with --resume")
    finally:
        logger.close()
        if (run_dir / "metrics.csv").exists():
            print("curves:", plot_metrics(run_dir / "metrics.csv"))


if __name__ == "__main__":
    main()
