from .distributions import ACTION_DIMS, MultiCategorical
from .mlp import ActorCritic
from .rnn import RecurrentActorCritic, ScannedRNN

RECURRENT_KINDS = ("gru", "lstm")


def is_recurrent(kind: str) -> bool:
    """True for models that carry a memory (hstate) between steps."""
    return kind in RECURRENT_KINDS


def make_model(model_cfg, action_dims=ACTION_DIMS, num_rays=90):
    """train.model config -> flax module. num_rays: ray count of the obs (0 = no rays, e.g. toy env)."""
    if model_cfg.kind == "mlp":
        return ActorCritic(action_dims=tuple(action_dims), hidden=model_cfg.hidden)
    if is_recurrent(model_cfg.kind):
        return RecurrentActorCritic(action_dims=tuple(action_dims), hidden=model_cfg.hidden, num_rays=num_rays,
                                    cell=model_cfg.kind)
    raise ValueError(f"train.model.kind: unknown or not implemented yet: {model_cfg.kind!r}")