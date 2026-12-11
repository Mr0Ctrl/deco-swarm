from .distributions import ACTION_DIMS, MultiCategorical
from .mlp import ActorCritic


def make_model(model_cfg, action_dims=ACTION_DIMS):
    """train.model config -> flax module."""
    if model_cfg.kind == "mlp":
        return ActorCritic(action_dims=tuple(action_dims), hidden=model_cfg.hidden)
    raise ValueError(f"train.model.kind: unknown or not implemented yet: {model_cfg.kind!r}")
