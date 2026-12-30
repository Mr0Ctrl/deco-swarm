from typing import NamedTuple

import jax
import jax.numpy as jnp

HOME, CARRIED, STRAY = 0, 1, 2 # flag_state values
RED, BLUE = 0, 1

class EnvState(NamedTuple):
    pos: jax.Array # (N, 2)
    heading_deg: jax.Array # (N,)
    alive: jax.Array # (N,) bool  False while waiting to respawn
    respawn_timer: jax.Array # (N,)   seconds left until respawn
    tag_cooldown: jax.Array # (N,)   seconds left until the laser can fire again
    flag_pos: jax.Array # (2, 2) [team] -> xy
    flag_state: jax.Array # (2,) int  HOME / CARRIED / STRAY
    flag_carrier: jax.Array # (2,) int  agent index, -1 = none
    stray_timer: jax.Array # (2,)   seconds on the ground
    score: jax.Array # (2,) int
    step: jax.Array # () int  decision steps
    prev_action: jax.Array # (N, 4) int  last action (part of the observation)
    beam_fired: jax.Array # (N,) bool  fired during the last decision step (viewer only)
    beam_end: jax.Array # (N, 2)  end point of that beam (viewer only)
    map_id: jax.Array # () int  which of the env's arenas this match is played on
    map_probs: jax.Array # (M,)  map sampling probabilities for the next auto-reset (curriculum)
    flipped: jax.Array # () bool  whether the active arena is vertically reflected (y -> H - y)
    gate_u: jax.Array # (G,) float32  gate position in [0, 1] (0=A, 1=B)
    gate_target: jax.Array # (G,) float32  gate target endpoint (0.0 or 1.0)
    gate_timer: jax.Array # (G,) float32  seconds left in dwell at target
    arena: object = None # Arena of this match (fixed map, possibly flipped, or a generated one)

class Events(NamedTuple):
    """Per-agent game events. All (N,) bool, OR-ed over the ticks of one decision step."""
    picked_up: jax.Array # picked up the enemy flag
    returned: jax.Array # returned own stray flag
    captured: jax.Array # scored a capture
    collided: jax.Array # touched a wall
    tagged_enemy: jax.Array # this agent's laser tagged an enemy
    tagged_carrier: jax.Array # ... and that enemy was carrying a flag
    got_tagged: jax.Array # this agent was tagged

def no_events(n):
    return Events(*(jnp.zeros(n, bool) for _ in Events._fields))

def agent_team(n):
    """[red_0..red_k, blue_0..blue_k] -> [0, .., 0, 1, .., 1]."""
    return (jnp.arange(n) >= n // 2).astype(jnp.int32)

def carrying_mask(flag_state, flag_carrier, n):
    """(N,) bool: which agents carry a flag."""
    idx = jnp.arange(n)
    return jnp.any((flag_state[:, None] == CARRIED) & (flag_carrier[:, None] == idx[None, :]), axis=0)

def initial_state(pos, heading_deg, flag_stand, map_id=0, map_probs=None, flipped=False,
                  gate_u=None, gate_target=None, gate_timer=None, arena=None):
    n = pos.shape[0]
    map_probs = jnp.ones(1, jnp.float32) if map_probs is None else map_probs
    pos = pos.astype(jnp.float32)
    z0 = jnp.zeros(0, jnp.float32)
    return EnvState(
        pos=pos,
        heading_deg=heading_deg.astype(jnp.float32),
        alive=jnp.ones(n, bool),
        respawn_timer=jnp.zeros(n),
        tag_cooldown=jnp.zeros(n),
        flag_pos=flag_stand,
        flag_state=jnp.full(2, HOME, jnp.int32),
        flag_carrier=jnp.full(2, -1, jnp.int32),
        stray_timer=jnp.zeros(2),
        score=jnp.zeros(2, jnp.int32),
        step=jnp.array(0, jnp.int32),
        prev_action=jnp.zeros((n, 4), jnp.int32),
        beam_fired=jnp.zeros(n, bool),
        beam_end=pos,
        map_id=jnp.asarray(map_id, jnp.int32),
        map_probs=jnp.asarray(map_probs, jnp.float32),
        flipped=jnp.asarray(flipped, bool),
        gate_u=z0 if gate_u is None else jnp.asarray(gate_u, jnp.float32),
        gate_target=z0 if gate_target is None else jnp.asarray(gate_target, jnp.float32),
        gate_timer=z0 if gate_timer is None else jnp.asarray(gate_timer, jnp.float32),
        arena=arena,
    )
