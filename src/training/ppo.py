"""IPPO with parameter sharing, fully jitted (JaxMARL make_train pattern, adapted).

One update = rollout (scan over num_steps, vmap over num_envs)
           -> GAE -> update_epochs x num_minibatches gradient steps.
train_chunk runs log.updates_per_chunk updates inside a single jit; Python logs/checkpoints between chunks.
"""
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState

from src.envs.wrappers import LogWrapper
from src.models import MultiCategorical, is_recurrent, make_model
from src.training.gae import compute_gae


class Transition(NamedTuple):
    """One decision step, agent axis flattened: every field is (B, ...) with B = num_envs * N."""
    obs: jax.Array # (B, obs_size) observation the action was chosen from
    action: jax.Array # (B, num_heads) int32
    log_prob: jax.Array # (B,) log pi_old(action | obs)
    value: jax.Array # (B,) V_old(obs)
    reward: jax.Array # (B,)
    done: jax.Array # (B,) episode ended at this step (terminated | truncated, decision 2.2.4-A)
    valid: jax.Array # (B,) bool, False rows (passive agents) are excluded from the loss
    reset: jax.Array # (B,) bool, obs is the first of an episode (= previous done): GRU memory is wiped


class RunnerState(NamedTuple):
    train_state: TrainState
    env_state: Any        # LogEnvState batched over envs
    last_obs: jax.Array   # (num_envs, N, obs_size)
    hstate: jax.Array     # (B, H) GRU memory of every agent; (B, 1) unused zeros for the MLP
    last_done: jax.Array  # (B,) bool, the previous step ended an episode -> reset flag of last_obs
    key: jax.Array


class Trainer(NamedTuple):
    init: Callable  # key -> RunnerState
    train_chunk: Callable # RunnerState -> (RunnerState, metrics dict of (updates_per_chunk,) arrays), jitted
    rollout: Callable # RunnerState -> (RunnerState, Transition (T, B, ...), episode info); for tests
    loss_fn: Callable # (params, Transition, advantages, targets) -> (loss, metrics); for tests
    num_updates: int # total updates implied by total_timesteps
    act_step: Callable # (params, hstate (B, H), obs (B, F), reset (B,)) -> hstate, logits, value; any batch size
    initial_hstate: Callable # b -> empty memory (b, H)


def masked_mean(x, mask):
    return jnp.sum(jnp.where(mask, x, 0.0)) / jnp.maximum(jnp.sum(mask), 1)


def ppo_loss(params, forward, action_dims, ppo, batch: Transition, advantages, targets, hstate0=None):
    """Clipped PPO loss over valid rows. Returns (total, metrics).

    forward(params, hstate0, batch) -> logits, value: re-runs the network on the batch
    (MLP: any row layout; GRU: whole sequences (T, b, ...) starting from hstate0 (b, H)).
    """
    logits, value = forward(params, hstate0, batch)
    dist = MultiCategorical(logits, action_dims)
    log_prob = dist.log_prob(batch.action)
    m = batch.valid
    mean = lambda x: masked_mean(x, m)

    # advantage normalization inside the minibatch (valid rows only)
    mu = mean(advantages)
    std = jnp.sqrt(mean((advantages - mu) ** 2))
    adv = (advantages - mu) / (std + 1e-8)

    # actor: don't let the probability ratio move outside [1 - eps, 1 + eps]
    log_ratio = log_prob - batch.log_prob
    ratio = jnp.exp(log_ratio)
    clipped = jnp.clip(ratio, 1.0 - ppo.clip_eps, 1.0 + ppo.clip_eps)
    actor_loss = -mean(jnp.minimum(ratio * adv, clipped * adv))

    # critic: clipped value loss around the rollout-time value
    value_clipped = batch.value + jnp.clip(value - batch.value, -ppo.clip_eps, ppo.clip_eps)
    critic_loss = 0.5 * mean(jnp.maximum((value - targets) ** 2, (value_clipped - targets) ** 2))

    entropy = mean(dist.entropy())
    total = actor_loss + ppo.vf_coef * critic_loss - ppo.ent_coef * entropy
    metrics = {
        "loss/total": total,
        "loss/actor": actor_loss,
        "loss/critic": critic_loss,
        "entropy": entropy,
        "approx_kl": mean((ratio - 1.0) - log_ratio),                    # how far the policy moved
        "clip_frac": mean((jnp.abs(ratio - 1.0) > ppo.clip_eps).astype(jnp.float32)),
    }
    return total, metrics


def make_train(train_cfg, env) -> Trainer:
    """train_cfg: TrainConfig (ppo/model/log). env: CTFEnv-like (reset/step, num_agents, obs_size, action_dims)."""
    ppo = train_cfg.ppo
    env = LogWrapper(env)
    E, N, T = ppo.num_envs, env.num_agents, ppo.num_steps
    B = E * N
    action_dims = tuple(env.action_dims)
    if (T * B) % ppo.num_minibatches:
        raise ValueError(f"num_steps * num_envs * N = {T * B} not divisible by num_minibatches={ppo.num_minibatches}")
    # train.py always runs whole chunks: round up so the lr schedule ends exactly at the last update
    per_chunk = train_cfg.log.updates_per_chunk
    num_updates = max(1, -(-(ppo.total_timesteps // (E * T)) // per_chunk)) * per_chunk

    net = make_model(train_cfg.model, action_dims, num_rays=getattr(env, "num_rays", 0))
    recurrent = is_recurrent(train_cfg.model.kind)
    if recurrent and B % ppo.num_minibatches:
        raise ValueError(f"GRU minibatches split the B = {B} sequences: not divisible by {ppo.num_minibatches}")
    in_play = jnp.asarray(getattr(env, "in_play", jnp.ones(N, bool)), bool)   # (N,) passive agents -> False
    valid = jnp.tile(in_play, E)                                                # (B,) env-major like reshape(B)
    num_maps = getattr(env, "num_maps", 0)                                      # 0: env without maps (toy)

    grad_steps = num_updates * ppo.update_epochs * ppo.num_minibatches
    lr = optax.linear_schedule(ppo.lr, 0.0, max(grad_steps, 1)) if ppo.anneal_lr else ppo.lr
    tx = optax.chain(optax.clip_by_global_norm(ppo.max_grad_norm), optax.adam(lr, eps=1e-5))

    # ---- one interface for both models ----
    def initial_hstate(b):
        return net.initial_carry(b) if recurrent else jnp.zeros((b, 1))

    def act_step(params, hstate, obs, reset):
        """One decision step: obs (B, F), reset (B,) -> hstate, logits (B, A), value (B,)."""
        if recurrent:                                    # time axis of length 1
            hstate, logits, value = net.apply(params, hstate, (obs[None], reset[None]))
            return hstate, logits[0], value[0]
        logits, value = net.apply(params, obs)
        return hstate, logits, value

    def forward(params, hstate0, batch):
        """Re-run the network on stored steps. GRU: batch is (T, b, ...) sequences from hstate0."""
        if recurrent:
            _, logits, value = net.apply(params, hstate0, (batch.obs, batch.reset))
            return logits, value
        return net.apply(params, batch.obs)

    def loss_fn(params, batch, adv, targets, hstate0=None):
        return ppo_loss(params, forward, action_dims, ppo, batch, adv, targets, hstate0)

    def init(key):
        k_net, k_env, k_run = jax.random.split(key, 3)
        if recurrent:
            params = net.init(k_net, initial_hstate(1), (jnp.zeros((1, 1, env.obs_size)), jnp.zeros((1, 1), bool)))
        else:
            params = net.init(k_net, jnp.zeros((1, env.obs_size)))
        train_state = TrainState.create(apply_fn=net.apply, params=params, tx=tx)
        obs, env_state = jax.vmap(env.reset)(jax.random.split(k_env, E))
        return RunnerState(train_state, env_state, obs, initial_hstate(B), jnp.zeros(B, bool), k_run)

    # ---- 1) rollout ----
    def env_step(runner: RunnerState, _):
        key, k_act, k_env = jax.random.split(runner.key, 3)
        obs = runner.last_obs.reshape(B, -1)
        reset = runner.last_done
        hstate, logits, value = act_step(runner.train_state.params, runner.hstate, obs, reset)
        dist = MultiCategorical(logits, action_dims)
        action = dist.sample(k_act)
        log_prob = dist.log_prob(action)

        next_obs, env_state, reward, term, trunc, info = jax.vmap(env.step)(
            jax.random.split(k_env, E), runner.env_state, action.reshape(E, N, -1))
        done = jnp.repeat(term | trunc, N)                                       # (E,) -> (B,)
        tr = Transition(obs, action, log_prob, value, reward.reshape(B), done, valid, reset)
        ep = {k: info[k] for k in ("returned_episode", "returned_episode_return",
                                   "returned_episode_length", "success")}
        if num_maps:
            ep["map_id"] = info["map_id"]                                        # map of the finished episode
        return RunnerState(runner.train_state, env_state, next_obs, hstate, done, key), (tr, ep)

    def rollout(runner):
        runner, (traj, ep) = jax.lax.scan(env_step, runner, None, length=T)
        return runner, traj, ep

    # ---- 3) learn ----
    def minibatch_step(train_state, mb):
        batch, adv, targets, hstate0 = mb
        (_, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(train_state.params, batch, adv, targets, hstate0)
        return train_state.apply_gradients(grads=grads), metrics

    def make_epoch(data, init_hstate):
        """data = (traj, advantages, targets), each (T, B, ...); init_hstate (B, H) at rollout start.

        MLP: shuffle single steps (T*B rows). GRU: shuffle whole sequences (the B axis) and keep
        time order, so each minibatch can be re-run from its init_hstate.
        """
        def epoch(carry, _):
            train_state, key = carry
            key, k = jax.random.split(key)
            M = ppo.num_minibatches
            if recurrent:
                perm = jax.random.permutation(k, B)
                seqs = lambda x: jnp.moveaxis(x[:, perm].reshape((T, M, -1) + x.shape[2:]), 1, 0)  # (M, T, B/M, ...)
                mbs = (*jax.tree.map(seqs, data), init_hstate[perm].reshape((M, -1) + init_hstate.shape[1:]))
            else:
                perm = jax.random.permutation(k, T * B)
                rows = lambda x: x.reshape((T * B,) + x.shape[2:])[perm].reshape((M, -1) + x.shape[2:])  # (M, T*B/M, ...)
                mbs = (*jax.tree.map(rows, data), jnp.zeros((M,)))      # no memory: dummy hstate0
            train_state, metrics = jax.lax.scan(minibatch_step, train_state, mbs)
            return (train_state, key), metrics
        return epoch

    def episode_metrics(ep):
        ended = ep["returned_episode"]                                           # (T, E)
        per_agent = ended[..., None] & in_play                                   # (T, E, N)
        n_ep = jnp.sum(ended)
        safe = lambda total, count: total / jnp.maximum(count, 1)
        per_map = {}
        if num_maps:   # (M,) counts for the curriculum; train.py takes them out before logging
            on_map = jax.nn.one_hot(ep["map_id"], num_maps) * ended[..., None]   # (T, E, M)
            per_map = {"map_episodes": on_map.sum((0, 1)),
                       "map_successes": (on_map * ep["success"][..., None]).sum((0, 1))}
        return {
            **per_map,
            "episodes": n_ep,
            "return": safe(jnp.sum(jnp.where(per_agent, ep["returned_episode_return"], 0.0)), jnp.sum(per_agent)),
            "success_rate": safe(jnp.sum(ep["success"] & ended), n_ep),
            "ep_len": safe(jnp.sum(jnp.where(ended, ep["returned_episode_length"], 0)), n_ep),
        }

    def update_step(runner, _):
        init_hstate = runner.hstate                       # memory at the start of this rollout
        runner, traj, ep = rollout(runner)
        # ---- 2) GAE: bootstrap from the critic's value of the observation after the rollout ----
        _, _, last_value = act_step(runner.train_state.params, runner.hstate,
                                    runner.last_obs.reshape(B, -1), runner.last_done)
        adv, targets = compute_gae(traj.reward, traj.value, traj.done, last_value, ppo.gamma, ppo.gae_lambda)

        key, k = jax.random.split(runner.key)
        epoch = make_epoch((traj, adv, targets), init_hstate)
        (train_state, _), loss_m = jax.lax.scan(epoch, (runner.train_state, k), None, length=ppo.update_epochs)
        metrics = {**episode_metrics(ep), **jax.tree.map(jnp.mean, loss_m)}
        return runner._replace(train_state=train_state, key=key), metrics

    @jax.jit
    def train_chunk(runner):
        return jax.lax.scan(update_step, runner, None, length=train_cfg.log.updates_per_chunk)

    return Trainer(init, train_chunk, rollout, loss_fn, num_updates, act_step, initial_hstate)
