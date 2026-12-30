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
from src.models import ACTION_DIMS, MultiCategorical, is_recurrent, make_model
from src.training.checkpoint import CKPT_NAME, load_meta


class Policy(NamedTuple):
    cfg: Any        # Configs the run was trained with
    meta: dict      # latest.json (update, env_steps, exp, map, seed, ...)
    model: Any      # flax module
    params: Any     # variables dict for model.apply
    recurrent: bool # GRU model: carries a memory between steps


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
    model = make_model(cfg.train.model, ACTION_DIMS, num_rays=cfg.agent.perception.ray_count)
    recurrent = is_recurrent(cfg.train.model.kind)
    if recurrent:                                                          # structure + shapes
        template = model.init(jax.random.key(0), model.initial_carry(1),
                              (jnp.zeros((1, 1, obs_size)), jnp.zeros((1, 1), bool)))
    else:
        template = model.init(jax.random.key(0), jnp.zeros((1, obs_size)))
    raw = serialization.msgpack_restore((ckpt / f"{CKPT_NAME}.msgpack").read_bytes())
    params = serialization.from_state_dict(template, raw["train_state"]["params"])
    return Policy(cfg, meta, model, params, recurrent)


def initial_hstate(policy: Policy, n: int):
    """Empty memory for n agents ((n, 1) unused zeros for the MLP)."""
    return policy.model.initial_carry(n) if policy.recurrent else jnp.zeros((n, 1))


def make_act(policy: Policy, greedy: bool = False):
    """Jitted (params, hstate (N, H), obs (N, obs_size), reset (N,), key)
    -> (hstate, actions (N, 4), values (N,), probs per head).

    reset[i] = True: agent i starts a new match, its GRU memory is wiped first (ignored by the MLP).
    """
    def act(params, hstate, obs, reset, key):
        if policy.recurrent:                                  # one step = time axis of length 1
            hstate, logits, value = policy.model.apply(params, hstate, (obs[None], reset[None]))
            logits, value = logits[0], value[0]
        else:
            logits, value = policy.model.apply(params, obs)
        dist = MultiCategorical(logits, ACTION_DIMS)
        action = dist.mode() if greedy else dist.sample(key)
        probs = tuple(jnp.exp(lp) for lp in dist.log_probs)   # one (N, dim) array per head
        return hstate, action, value, probs
    return jax.jit(act)
