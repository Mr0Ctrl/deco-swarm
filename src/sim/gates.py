"""Sliding gate dynamics (A <-> B) in pure JAX.

Each active gate starts cleanly at endpoint A (u=0) or B (u=1), paired with its
symmetric twin via ``arena.gate_pair_id``. Motion is currently periodic
(dwell -> slide at constant speed <= max_wall_speed_mps -> dwell); switching to
random dwell times later only needs changing how ``next_timer`` is reloaded.
"""
import jax
import jax.numpy as jnp

from src.configs.arena import Arena

_EPS = 1e-6


def init_gates(key, arena: Arena):
    """Sample symmetric binary starting states (A=0 or B=1) for every gate."""
    G = arena.gate_mask.shape[0]
    bits = jax.random.bernoulli(key, 0.5, shape=(G,)).astype(jnp.float32)
    target = jnp.where(arena.gate_mask, bits[arena.gate_pair_id], 0.0)
    u = target
    timer = jnp.where(arena.gate_mask, arena.gate_dwell, 0.0)
    return u, target, timer


def step_gates(gate_u, gate_target, gate_timer, arena: Arena, dt):
    """Advance periodic sliding gates by ``dt`` seconds."""
    d1 = jnp.linalg.norm(arena.gate_b[:, :2] - arena.gate_a[:, :2], axis=-1)
    d2 = jnp.linalg.norm(arena.gate_b[:, 2:] - arena.gate_a[:, 2:], axis=-1)
    travel = jnp.maximum(d1, d2)
    # Fastest endpoint moves at exactly gate_speed (m/s).
    rate = arena.gate_speed / jnp.maximum(travel, _EPS)

    at_target = jnp.abs(gate_target - gate_u) <= _EPS
    direction = jnp.sign(gate_target - gate_u)
    moved_u = jnp.where(
        direction >= 0.0,
        jnp.minimum(gate_u + rate * dt, gate_target),
        jnp.maximum(gate_u - rate * dt, gate_target),
    )

    new_timer = jnp.maximum(gate_timer - dt, 0.0)
    flip = at_target & (new_timer <= _EPS) & arena.gate_mask & (travel > _EPS)

    next_u = jnp.where(at_target, gate_u, moved_u)
    next_target = jnp.where(flip, 1.0 - gate_target, gate_target)
    next_timer = jnp.where(at_target, jnp.where(flip, arena.gate_dwell, new_timer), gate_timer)

    next_u = jnp.where(arena.gate_mask, next_u, 0.0)
    next_target = jnp.where(arena.gate_mask, next_target, 0.0)
    next_timer = jnp.where(arena.gate_mask, next_timer, 0.0)
    return next_u, next_target, next_timer


def gate_segments(gate_u, arena: Arena):
    """Interpolated gate segments (G, 4) and mask (G,)."""
    segs = arena.gate_a + gate_u[:, None] * (arena.gate_b - arena.gate_a)
    segs = jnp.where(arena.gate_mask[:, None], segs, 0.0)
    return segs, arena.gate_mask


def active_segments(arena: Arena, gate_u):
    """Static + live gate segments concatenated for collision, laser, and raycast."""
    g_segs, g_mask = gate_segments(gate_u, arena)
    return (jnp.concatenate([arena.segments, g_segs], axis=0),
            jnp.concatenate([arena.segment_mask, g_mask], axis=0))
