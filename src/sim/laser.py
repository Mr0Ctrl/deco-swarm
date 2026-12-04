"""Laser tagging, flag drop and respawn (ported from main's ctf_world, vectorized).

Rules (entegrasyon_kararlari C1-C5):
- one hit tags (no shield); the beam hits the nearest alive enemy along the heading,
  within `tagger.range_m` and in front of the nearest wall. Teammates do not block it.
- a tagged agent drops a carried flag where it stands (the flag becomes STRAY),
  is removed from play and respawns after `rules.respawn_s` at its fixed team spawn.
- no spawn protection.
"""
import jax.numpy as jnp

from .raycast import _ray_circles, _ray_segments
from .state import CARRIED, STRAY, EnvState, carrying_mask


def fire_lasers(pos, heading_deg, alive, team, can_fire, segments, segment_mask, radius, range_m):
    """One beam per agent along its heading.

    Returns hit (N, N) bool [shooter, target] and beam_end (N, 2) (shooter pos if it did not fire).
    """
    n = pos.shape[0]
    h = jnp.deg2rad(heading_deg)
    d = jnp.stack([jnp.cos(h), jnp.sin(h)], axis=-1)                      # (N, 2)
    dirs = d[:, None, :]                                                   # (N, 1, 2): one ray each

    t_wall = jnp.min(_ray_segments(pos, dirs, segments, segment_mask)[:, 0, :], axis=-1)        # (N,)
    targets = alive[None, :] & (team[None, :] != team[:, None])            # (N, N) alive enemies
    t_agent = _ray_circles(pos, dirs, pos, jnp.full(n, radius), targets[:, None, :])[:, 0, :]   # (N, N)

    j = jnp.argmin(t_agent, axis=-1)
    t_hit = jnp.min(t_agent, axis=-1)
    ok = can_fire & (t_hit <= range_m) & (t_hit < t_wall)
    hit = ok[:, None] & (jnp.arange(n)[None, :] == j[:, None])

    end_d = jnp.where(can_fire, jnp.minimum(jnp.minimum(t_wall, t_hit), range_m), 0.0)
    return hit, pos + d * end_d[:, None]


def respawn(state: EnvState, home_pose, dt):
    """Count down respawn timers; agents whose timer ran out reappear at home_pose (N, 3)."""
    timer = jnp.where(state.alive, 0.0, jnp.maximum(state.respawn_timer - dt, 0.0))
    back = ~state.alive & (timer <= 0.0)
    return state._replace(
        pos=jnp.where(back[:, None], home_pose[:, :2], state.pos),
        heading_deg=jnp.where(back, home_pose[:, 2], state.heading_deg),
        alive=state.alive | back,
        respawn_timer=timer,
    )


def tag(state: EnvState, fire, team, segments, segment_mask, radius, tagger, rules):
    """Fire, tag and drop flags for one physics tick (cooldowns must already be counted down).

    Returns (state, (tagged_enemy, tagged_carrier, got_tagged)), each (N,) bool.
    """
    n = state.pos.shape[0]
    carrying = carrying_mask(state.flag_state, state.flag_carrier, n)
    can_fire = fire & state.alive & (state.tag_cooldown <= 0.0)
    if not tagger.carrier_can_fire:  # static config
        can_fire = can_fire & ~carrying

    hit, beam_end = fire_lasers(state.pos, state.heading_deg, state.alive, team, can_fire,
                                segments, segment_mask, radius, tagger.range_m)
    got_tagged = jnp.any(hit, axis=0)
    tagged_enemy = jnp.any(hit, axis=1)
    tagged_carrier = jnp.any(hit & carrying[None, :], axis=1)

    # a tagged carrier drops the flag where it stands
    cidx = jnp.maximum(state.flag_carrier, 0)
    drop = (state.flag_state == CARRIED) & got_tagged[cidx]                # (2,)
    flag_state = jnp.where(drop, STRAY, state.flag_state)
    flag_carrier = jnp.where(drop, -1, state.flag_carrier)
    flag_pos = jnp.where(drop[:, None], state.pos[cidx], state.flag_pos)
    stray_timer = jnp.where(drop, 0.0, state.stray_timer)

    state = state._replace(
        alive=state.alive & ~got_tagged,
        respawn_timer=jnp.where(got_tagged, rules.respawn_s, state.respawn_timer),
        tag_cooldown=jnp.where(can_fire, tagger.cooldown_s, state.tag_cooldown),
        flag_pos=flag_pos, flag_state=flag_state, flag_carrier=flag_carrier, stray_timer=stray_timer,
        beam_fired=state.beam_fired | can_fire,
        beam_end=jnp.where(can_fire[:, None], beam_end, state.beam_end),
    )
    return state, (tagged_enemy, tagged_carrier, got_tagged)
