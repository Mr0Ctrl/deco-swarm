"""Map curriculum (documents/map_curriculum.md): stages of maps from easy to hard.

- Every env draws its next map on reset from `probs(stage)`: (1 - replay) on the current stage's
  training maps, `replay` on maps of earlier stages (so earlier skills are not forgotten).
- Held-out eval maps are never trained on (probability 0); they measure generalization.
- Stage k -> k+1 once training success on stage k AND success on each of its eval maps >= advance_at.

The probabilities live in the env state (`EnvState.map_probs`), so advancing a stage is a data
change between chunks: nothing recompiles.
"""
from dataclasses import asdict, dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from src.configs import ConfigError, compile_arena
from src.envs.procedural import PROCEDURAL, build_procgen
from src.models import MultiCategorical

TOP_KEYS = {"advance_at", "replay", "min_episodes", "eval_envs", "max_chunks_per_stage", "stages"}
STAGE_KEYS = {"name", "train", "eval"}


@dataclass(frozen=True)
class Stage:
    name: str
    train: tuple[str, ...]          # map names under configs/maps/, without .yaml
    eval: tuple[str, ...] = ()      # held-out maps of this stage


@dataclass(frozen=True)
class Curriculum:
    stages: tuple[Stage, ...]
    advance_at: float = 0.9
    replay: float = 0.25
    min_episodes: int = 500
    eval_envs: int = 64
    max_chunks_per_stage: int = 0   # > 0: move on after this many chunks even if the gate is not met

    def __post_init__(self):
        if not self.stages or any(not s.train for s in self.stages):
            raise ConfigError("curriculum: every stage needs at least one training map")
        if not 0.0 < self.advance_at <= 1.0 or not 0.0 <= self.replay < 1.0:
            raise ConfigError("curriculum: advance_at must be in (0, 1], replay in [0, 1)")
        trained = {m for s in self.stages for m in s.train}
        leaked = trained & set(self.eval_maps)
        if leaked:
            raise ConfigError(f"curriculum: eval maps must never be trained on: {sorted(leaked)}")

    # ---- maps ----
    @property
    def maps(self) -> tuple[str, ...]:
        """Every map once, in order of first use: index = map_id in the env."""
        return tuple(dict.fromkeys(m for s in self.stages for m in (*s.train, *s.eval)))

    @property
    def eval_maps(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(m for s in self.stages for m in s.eval))

    def ids(self, names) -> list[int]:
        return [self.maps.index(n) for n in names]

    def probs(self, stage: int) -> np.ndarray:
        """(M,) map sampling probabilities while training on `stage`."""
        current = self.stages[stage].train
        earlier = [m for m in dict.fromkeys(m for s in self.stages[:stage] for m in s.train) if m not in current]
        p = np.zeros(len(self.maps), np.float32)
        replay = self.replay if earlier else 0.0
        p[self.ids(current)] = (1.0 - replay) / len(current)
        if earlier:
            p[self.ids(earlier)] = replay / len(earlier)
        return p

    # ---- advancing ----
    def stage_success(self, stage: int, map_episodes, map_successes):
        """(success rate, episodes) over the training maps of `stage` from per-map counts (M,)."""
        ids = self.ids(self.stages[stage].train)
        n = float(np.sum(np.asarray(map_episodes)[ids]))
        return (float(np.sum(np.asarray(map_successes)[ids])) / n if n else float("nan")), n

    def ready_to_advance(self, stage: int, train_rate: float, train_episodes: float, eval_rates: dict,
                         chunks_in_stage: int = 0) -> bool:
        """eval_rates: {eval map: success}. chunks_in_stage: chunks trained on this stage so far.

        True when training success and every eval map of the stage reach advance_at, or when the
        stage has used up max_chunks_per_stage (so a too-hard eval map can't stall the run). False on the last stage.
        """
        if stage >= len(self.stages) - 1:
            return False
        if self.max_chunks_per_stage and chunks_in_stage >= self.max_chunks_per_stage:
            return True
        if train_episodes < self.min_episodes:
            return False
        if not train_rate >= self.advance_at:            # also False for nan
            return False
        return all(eval_rates[m] >= self.advance_at for m in self.stages[stage].eval)

    # ---- (de)serialization ----
    def to_dict(self) -> dict:
        d = asdict(self)
        d["stages"] = [{"name": s["name"], "train": list(s["train"]), "eval": list(s["eval"])} for s in d["stages"]]
        return d


def curriculum_from_dict(raw: dict) -> Curriculum:
    if not isinstance(raw, dict) or set(raw) - TOP_KEYS or "stages" not in raw:
        raise ConfigError(f"curriculum: keys must be a subset of {sorted(TOP_KEYS)} incl. 'stages'")
    stages = []
    for i, s in enumerate(raw["stages"]):
        if set(s) - STAGE_KEYS or "name" not in s or "train" not in s:
            raise ConfigError(f"curriculum.stages[{i}]: keys must be name, train (, eval)")
        stages.append(Stage(str(s["name"]), tuple(s["train"]), tuple(s.get("eval") or ())))
    rest = {k: raw[k] for k in TOP_KEYS - {"stages"} if k in raw}
    return Curriculum(stages=tuple(stages), **rest)


def load_curriculum(path) -> Curriculum:
    return curriculum_from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def single_map(name: str) -> Curriculum:
    """A plain one-map run as a one-stage curriculum (same code path in train.py)."""
    return Curriculum(stages=(Stage("single", (name,)),))


def compile_maps(curriculum: Curriculum, maps_dir, physics, procedural_cfg=None):
    """One Arena per curriculum map. `procedural` gets a same-shaped placeholder (generated per reset)."""
    out = []
    for m in curriculum.maps:
        if m == PROCEDURAL:
            if procedural_cfg is None:
                raise ValueError("curriculum uses 'procedural': pass procedural_cfg (environment.procedural)")
            out.append(build_procgen(procedural_cfg, physics).template)
        else:
            out.append(compile_arena(Path(maps_dir) / f"{m}.yaml", physics))
    return out


def procedural_ids(curriculum: Curriculum) -> tuple:
    """Map ids that CTFEnv must generate at every reset."""
    return tuple(i for i, m in enumerate(curriculum.maps) if m == PROCEDURAL)


def short_name(map_name: str) -> str:
    return Path(map_name).name


# ---- runner helpers ----
def set_map_probs(runner, probs):
    """Write new map probabilities into every env of a PPO runner (LogEnvState -> EnvState)."""
    log_state = runner.env_state
    inner = log_state.env_state
    p = jnp.broadcast_to(jnp.asarray(probs, jnp.float32), inner.map_probs.shape)
    return runner._replace(env_state=log_state._replace(env_state=inner._replace(map_probs=p)))


def make_evaluator(env, act_step, initial_hstate, map_ids, envs_per_map):
    """Jitted (params, key) -> (len(map_ids),) success rate: one full episode per env on each map.

    act_step / initial_hstate: from the Trainer, so MLP and GRU are played the same way as in the
    rollout (GRU memory carried, wiped at episode starts). Uses sampled actions like training.
    Each env counts only its first episode (auto-reset is ignored).
    """
    ids = jnp.repeat(jnp.asarray(map_ids, jnp.int32), envs_per_map)
    E, N = ids.shape[0], env.num_agents
    steps = env.cfg.environment.episode.max_steps        # every first episode ends within this

    @jax.jit
    def evaluate(params, key):
        k_reset, key = jax.random.split(key)
        obs, state = jax.vmap(lambda k, m: env.reset(k, map_id=m))(jax.random.split(k_reset, E), ids)

        def body(carry, _):
            obs, state, hstate, reset, finished, success, key = carry
            key, k_act, k_env = jax.random.split(key, 3)
            hstate, logits, _ = act_step(params, hstate, obs.reshape(E * N, -1), reset)
            action = MultiCategorical(logits, env.action_dims).sample(k_act).reshape(E, N, -1)
            obs, state, _, term, trunc, _ = jax.vmap(env.step)(jax.random.split(k_env, E), state, action)
            success = success | (term & ~finished)
            finished = finished | term | trunc
            reset = jnp.repeat(term | trunc, N)                # next obs starts a new episode
            return (obs, state, hstate, reset, finished, success, key), None

        init = (obs, state, initial_hstate(E * N), jnp.ones(E * N, bool),
                jnp.zeros(E, bool), jnp.zeros(E, bool), key)
        (_, _, _, _, _, success, _), _ = jax.lax.scan(body, init, None, length=steps)
        return success.reshape(len(map_ids), envs_per_map).mean(axis=1)

    return evaluate
