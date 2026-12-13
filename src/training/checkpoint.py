"""Save / load the full training state, so a run can resume bit-identically.

ckpt/
├── latest.msgpack   flax.serialization bytes of the whole RunnerState
│                    (params, optimizer state + step, env states, last obs, RNG key)
└── latest.json      metadata: update, env_steps, SIM_CONTRACT version, git commit, exp, map, seed, config

The env state is saved too (not re-initialized), so "2 chunks + save + load + 2 chunks"
equals "4 chunks" exactly: running episodes simply continue after a resume.
"""
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import jax
from flax import serialization

from src.configs import to_dict

SIM_CONTRACT_VERSION = "v2"   # documents/SIM_CONTRACT.md; obs/action layout changes bump it
CKPT_NAME = "latest"


class CheckpointError(RuntimeError):
    pass


def git_info():
    """(commit hash, dirty?) of the repo, or ('unknown', None) outside git."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", None


def _to_saveable(runner):
    # typed PRNG keys can't be serialized directly; store their raw uint32 data
    return {"train_state": runner.train_state, "env_state": runner.env_state,
            "last_obs": runner.last_obs, "hstate": runner.hstate, "last_done": runner.last_done,
            "key": jax.random.key_data(runner.key)}


def _atomic_write(path: Path, data: bytes):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)        # a crash mid-write never leaves a half checkpoint


def save_checkpoint(ckpt_dir, runner, *, update, env_steps, cfg, extra=None):
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    commit, dirty = git_info()
    meta = {
        "update": int(update),
        "env_steps": int(env_steps),
        "sim_contract": SIM_CONTRACT_VERSION,
        "git_commit": commit,
        "git_dirty": dirty,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        **(extra or {}),
        "config": to_dict(cfg),
    }
    _atomic_write(ckpt_dir / f"{CKPT_NAME}.msgpack", serialization.to_bytes(_to_saveable(runner)))
    _atomic_write(ckpt_dir / f"{CKPT_NAME}.json", json.dumps(meta, indent=2).encode())
    return meta


def load_meta(ckpt_dir) -> dict:
    path = Path(ckpt_dir) / f"{CKPT_NAME}.json"
    if not path.exists():
        raise CheckpointError(f"no checkpoint in {ckpt_dir}")
    meta = json.loads(path.read_text())
    if meta.get("sim_contract") != SIM_CONTRACT_VERSION:
        raise CheckpointError(f"checkpoint was trained with SIM_CONTRACT {meta.get('sim_contract')!r}, "
                              f"code is {SIM_CONTRACT_VERSION!r}: observation/action layout differs")
    return meta


def load_checkpoint(ckpt_dir, target_runner):
    """target_runner: a fresh trainer.init(...) result giving the structure. Returns (runner, meta)."""
    meta = load_meta(ckpt_dir)
    data = (Path(ckpt_dir) / f"{CKPT_NAME}.msgpack").read_bytes()
    state = serialization.from_bytes(_to_saveable(target_runner), data)
    runner = target_runner._replace(train_state=state["train_state"], env_state=state["env_state"],
                                    last_obs=state["last_obs"], hstate=state["hstate"],
                                    last_done=state["last_done"], key=jax.random.wrap_key_data(state["key"]))
    return runner, meta
