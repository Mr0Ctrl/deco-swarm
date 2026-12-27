from dataclasses import dataclass

# agent.yaml
@dataclass(frozen=True)
class BodyConfig:
    radius_m: float
    linear_speed_mps: float
    angular_speed_dps: float

@dataclass(frozen=True)
class PerceptionConfig:
    ray_count: int
    fov_deg: float
    max_range_m: float

@dataclass(frozen=True)
class TaggerConfig:
    enabled: bool                    # False -> `fire` is a no-op, nobody gets tagged
    range_m: float
    cooldown_s: float
    hits_to_tag: int
    carrier_can_fire: bool

@dataclass(frozen=True)
class AgentConfig:
    body: BodyConfig
    perception: PerceptionConfig
    tagger: TaggerConfig

# ---- environment.yaml ----
@dataclass(frozen=True)
class EpisodeConfig:
    max_steps: int
    action_repeat: int
    team_size: int
    score_limit: int | None # None = time limit only (FTW)
    opponents: str # active | none (none: Blue never spawns, 1v0 tasks)

@dataclass(frozen=True)
class RulesConfig:
    requires_own_flag_at_home: bool
    flag_auto_return_s: float
    respawn_s: float

@dataclass(frozen=True)
class RewardsConfig:
    capture_reward: float
    win_reward: float
    pickup_reward: float
    return_reward: float
    tag_reward: float
    carrier_tag_bonus: float
    collision_penalty: float
    progress_weight: float # potential-based shaping toward the current target, 0 = off

@dataclass(frozen=True)
class EnvironmentConfig:
    episode: EpisodeConfig
    rules: RulesConfig
    rewards: RewardsConfig

# simulation.yaml
@dataclass(frozen=True)
class PhysicsConfig:
    tick_hz: float
    collision_iterations: int
    max_segments: int
    max_team_size: int
    max_moving_walls: int = 8
    max_wall_speed_mps: float = 3.0

@dataclass(frozen=True)
class SimulationConfig:
    physics: PhysicsConfig

# render.yaml
@dataclass(frozen=True)
class ScreenConfig:
    width_px: int
    height_px: int
    fps: int
    title: str

@dataclass(frozen=True)
class CameraConfig:
    pixels_per_meter: float
    default_zoom: float
    min_zoom: float
    max_zoom: float

@dataclass(frozen=True)
class RenderConfig:
    screen: ScreenConfig
    camera: CameraConfig

# train.yaml
@dataclass(frozen=True)
class PPOConfig:
    num_envs: int
    num_steps: int
    total_timesteps: int
    update_epochs: int
    num_minibatches: int
    lr: float
    anneal_lr: bool
    gamma: float
    gae_lambda: float
    clip_eps: float
    ent_coef: float
    vf_coef: float
    max_grad_norm: float

@dataclass(frozen=True)
class ModelConfig:
    kind: str # mlp | gru | lstm
    hidden: int

@dataclass(frozen=True)
class LogConfig:
    updates_per_chunk: int

@dataclass(frozen=True)
class TrainConfig:
    ppo: PPOConfig
    model: ModelConfig
    log: LogConfig


# all together: field name = file name
@dataclass(frozen=True)
class Configs:
    agent: AgentConfig
    environment: EnvironmentConfig
    simulation: SimulationConfig
    render: RenderConfig
    train: TrainConfig