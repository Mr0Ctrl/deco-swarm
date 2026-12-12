"""Load a trained policy from a run folder and act with it (viewer / evaluation).

Only the network params are restored from the checkpoint; optimizer and env states are ignored.
The run's own config (saved at training time) rebuilds the model, so today's config files
can change without breaking old runs.
"""
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from flax import serialization

from src.configs import from_dict
from src.models import ACTION_DIMS, MultiCategorical, make_model
from src.training.checkpoint import CKPT_NAME, load_meta


class Policy(NamedTuple):
    cfg: Any        # Configs the run was trained with
    meta: dict      # latest.json (update, env_steps, exp, map, seed, ...)
    model: Any      # flax module
    params: Any     # variables dict for model.apply


def _ckpt_dir(path) -> Path:
    """Accept either the run folder or its ckpt/ subfolder."""
    path = Path(path)
    return path / "ckpt" if (path / "ckpt").is_dir() else path


def load_run(run_dir):
    """(cfg, meta) of a run's latest checkpoint; checks the SIM_CONTRACT version."""
    meta = load_meta(_ckpt_dir(run_dir))
    return from_dict(meta["config"]), meta


def load_policy(run_dir, obs_size: int) -> Policy:
    ckpt = _ckpt_dir(run_dir)
    cfg, meta = load_run(ckpt)
    model = make_model(cfg.train.model, ACTION_DIMS)
    template = model.init(jax.random.key(0), jnp.zeros((1, obs_size)))   # structure + shapes
    raw = serialization.msgpack_restore((ckpt / f"{CKPT_NAME}.msgpack").read_bytes())
    params = serialization.from_state_dict(template, raw["train_state"]["params"])
    return Policy(cfg, meta, model, params)


def make_act(policy: Policy, greedy: bool = False):
    """Jitted (params, obs (N, obs_size), key) -> (actions (N, 4), values (N,), probs per head)."""
    def act(params, obs, key):
        logits, value = policy.model.apply(params, obs)
        dist = MultiCategorical(logits, ACTION_DIMS)
        action = dist.mode() if greedy else dist.sample(key)
        probs = tuple(jnp.exp(lp) for lp in dist.log_probs)   # one (N, dim) array per head
        return action, value, probs
    return jax.jit(act)
