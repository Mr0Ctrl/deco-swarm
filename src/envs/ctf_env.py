from functools import partial

import jax
import jax.numpy as jnp

from src.configs import ConfigError
from src.configs.arena import Arena, flip_arena_y, stack_arenas
from src.configs.schema import Configs
from src.sim.collision import collide
from src.sim.gates import active_segments, init_gates, step_gates
from src.sim.kinematics import decode_actions, integrate
from src.sim.laser import respawn, tag
from src.sim.raycast import RAY_FEATURES, cast_rays, flag_visibility, ray_features
from src.sim.rules import apply_rules
from src.sim.state import BLUE, HOME, RED, EnvState, agent_team, carrying_mask, initial_state, no_events

from .procedural import build_procgen, generate_arena

# self state: prev action (4), carrying, own flag home, enemy flag home, in own base, cooldown
NUM_SELF = 9

class CTFEnv:
    """2-team CTF on one or more arenas. Pure functions of (key, state, actions): jit/vmap from outside.

    arenas: one Arena or a list of them (curriculum). Each match is played on one arena,
    `state.map_id`; on (auto-)reset a new one is drawn with `state.map_probs`, so a curriculum
    changes the map mix by editing that array, without recompiling.
    procedural_ids: map ids whose arena is generated anew at every reset (src/envs/procedural.py);
    their entry in `arenas` is only a same-shaped placeholder. The match's arena lives in `state.arena`.
    """
    def __init__(self, cfg: Configs, arenas, map_probs=None, random_flip_y: bool = False, procedural_ids=()):
        self.cfg = cfg
        self.random_flip_y = random_flip_y
        arenas = [arenas] if isinstance(arenas, Arena) else list(arenas)
        self.num_maps = len(arenas)
        self.arenas = stack_arenas(arenas) # every leaf gets a leading (M,) axis
        self.procedural_ids = tuple(int(i) for i in procedural_ids)
        if any(not 0 <= i < self.num_maps for i in self.procedural_ids):
            raise ConfigError(f"procedural_ids {self.procedural_ids} out of range for {self.num_maps} maps")
        self.procedural_mask = jnp.zeros(self.num_maps, bool).at[jnp.asarray(self.procedural_ids, jnp.int32)].set(True)
        self.has_procedural = bool(self.procedural_ids)
        if self.has_procedural:
            self.procgen = build_procgen(cfg.environment.procedural, cfg.simulation.physics)
        self.has_gates = bool(self.arenas.gate_mask.any())
        if map_probs is None:
            map_probs = jnp.ones(self.num_maps)
        map_probs = jnp.asarray(map_probs, jnp.float32)
        if map_probs.shape != (self.num_maps,) or float(map_probs.sum()) <= 0:
            raise ConfigError(f"map_probs: expected {self.num_maps} non-negative weights, got {map_probs}")
        self.map_probs = map_probs / map_probs.sum() # default for reset(key)
        self.team_size = cfg.environment.episode.team_size
        self.num_agents = 2 * self.team_size
        self.agents = [f"red_{i}" for i in range(self.team_size)] + [f"blue_{i}" for i in range(self.team_size)]
        self.team = agent_team(self.num_agents)
        self.dt = 1.0 / cfg.simulation.physics.tick_hz
        p = cfg.agent.perception
        self.num_rays = p.ray_count # the model splits obs into rays (num_rays, RAY_FEATURES) + self state
        self.obs_size = p.ray_count * RAY_FEATURES + NUM_SELF
        self.action_dims = (3, 3, 3, 2)
        if int(self.arenas.spawn_mask.sum(axis=-1).min()) < self.team_size:
            raise ConfigError(f"arena has fewer spawns than team_size={self.team_size}")
        if cfg.agent.tagger.hits_to_tag != 1:
            raise ConfigError("agent.tagger.hits_to_tag: only 1 (single-hit tagging) is implemented")
        # respawn point: agent i of a team always comes back at that team's spawn i (C4)
        self.slot = jnp.arange(self.num_agents) % self.team_size
        self.home_poses = self.arenas.spawns[:, self.team, self.slot] # (M, N, 3)
        self.home_pose = self.home_poses[0] # map 0 (single-map envs)
        ep = cfg.environment.episode
        if ep.opponents not in ("active", "none"):
            raise ConfigError(f"environment.episode.opponents: expected 'active' | 'none' got {ep.opponents!r}")
        # agents taking part in the match; the rest stay dead forever (1v0 tasks)
        self.in_play = (self.team == RED) | (ep.opponents == "active") # (N,) bool

    def arena_of(self, state) -> Arena:
        """The arena this state's match is played on (chosen, flipped or generated at reset)."""
        return state.arena

    # reset
    def reset(self, key, map_probs=None, map_id=None):
        """map_id: force a map (eval/viewer). Otherwise drawn from map_probs (default: self.map_probs)."""
        probs = self.map_probs if map_probs is None else map_probs
        flipped = False
        if map_id is None:
            if self.num_maps == 1:
                map_id = 0 # no extra key split: single-map envs keep their random stream
            else:
                key, k = jax.random.split(key)
                map_id = jax.random.categorical(k, jnp.log(probs)) # log(0) = -inf: never drawn
            if self.random_flip_y:
                key, k_flip = jax.random.split(key)
                flipped = jax.random.bernoulli(k_flip)
        map_id = jnp.asarray(map_id, jnp.int32)
        a = jax.tree.map(lambda x: x[map_id], self.arenas)
        if self.has_procedural: # static: envs without procedural maps keep their random stream
            key, k_gen = jax.random.split(key)
            gen = generate_arena(k_gen, self.procgen, self.cfg.environment.procedural)
            a = jax.tree.map(lambda g, x: jnp.where(self.procedural_mask[map_id], g, x), gen, a)
        if self.random_flip_y:
            a = jax.lax.cond(flipped, flip_arena_y, lambda x: x, a)
        if self.cfg.environment.episode.random_spawn_heading: # stored in the arena: respawns use it too
            key, k_head = jax.random.split(key)
            h = jax.random.uniform(k_head, a.spawn_mask.shape, minval=0.0, maxval=360.0)
            a = a._replace(spawns=a.spawns.at[..., 2].set(jnp.where(a.spawn_mask, h, 0.0)))
        pos, heading = [], []
        key, k_spawn, k_gate = jax.random.split(key, 3)
        for t, k in enumerate(jax.random.split(k_spawn, 2)):
            mask = a.spawn_mask[t]
            score = jnp.where(mask, jax.random.uniform(k, mask.shape), 2.0)   # invalid spawns sort last
            idx = jnp.argsort(score)[: self.team_size]
            pos.append(a.spawns[t, idx, :2])
            heading.append(a.spawns[t, idx, 2])
        if self.has_gates:
            gu, gt, gtm = init_gates(k_gate, a)
        else:
            G = a.gate_mask.shape[0]
            gu = gt = gtm = jnp.zeros(G, jnp.float32)
        state = initial_state(jnp.concatenate(pos), jnp.concatenate(heading), a.flag_stand,
                              map_id, probs, flipped=flipped,
                              gate_u=gu, gate_target=gt, gate_timer=gtm, arena=a)._replace(alive=self.in_play)
        return self.get_obs(state), state
    
    # step
    def _tick(self, a: Arena, carry, _):
        """One physics tick on arena a: timers/respawn -> move -> collide -> laser -> flag rules."""
        state, actions, ev = carry
        body, tagger, rules = self.cfg.agent.body, self.cfg.agent.tagger, self.cfg.environment.rules
        if tagger.enabled: # static config: with the laser off nobody dies, so skip it all
            state = state._replace(tag_cooldown=jnp.maximum(state.tag_cooldown - self.dt, 0.0))
            state = respawn(state, a.spawns[self.team, self.slot], self.dt) # this match's (flipped) arena
            state = state._replace(alive=state.alive & self.in_play)

        if self.has_gates:
            gu, gt, gtm = step_gates(state.gate_u, state.gate_target, state.gate_timer, a, self.dt)
            state = state._replace(gate_u=gu, gate_target=gt, gate_timer=gtm)
            segs, seg_mask = active_segments(a, gu)
        else:
            segs, seg_mask = a.segments, a.segment_mask

        pos, heading = integrate(state.pos, state.heading_deg, actions, state.alive, body, self.dt)
        pos, wall_hit = collide(pos, state.alive, body.radius_m, segs, seg_mask, self.cfg.simulation.physics.collision_iterations)
        state = state._replace(pos=pos, heading_deg=heading)

        new_ev = no_events(self.num_agents)._replace(collided=wall_hit)
        if tagger.enabled:
            fire = decode_actions(actions)[3]
            state, (tagged_enemy, tagged_carrier, got_tagged) = tag(
                state, fire, self.team, segs, seg_mask, body.radius_m, tagger, rules)
            new_ev = new_ev._replace(tagged_enemy=tagged_enemy, tagged_carrier=tagged_carrier, got_tagged=got_tagged)

        state, rule_ev = apply_rules(state, a, body.radius_m, rules, self.dt)
        new_ev = new_ev._replace(picked_up=rule_ev.picked_up, returned=rule_ev.returned, captured=rule_ev.captured)
        ev = jax.tree.map(jnp.logical_or, ev, new_ev) # an event in any tick counts
        return (state, actions, ev), None

    # step
    def step(self, key, state: EnvState, actions):
        """actions (N, 4) int -> obs, state, reward (N,), terminated (), truncated (), info.

        terminated: a team reached score_limit. truncated: time limit (max_steps) without that.
        Either one auto-resets the env inside this step; info holds the values before the reset.
        """
        n = self.num_agents
        a = self.arena_of(state) # the map can only change at the auto-reset below
        target = self._progress_target(state, a) # fixed for the whole step (no jump on pickup)
        phi0, alive0 = self._potential(state.pos, target, a), state.alive
        state = state._replace(beam_fired=jnp.zeros(n, bool), beam_end=state.pos) # beams of this step only
        (state, _, ev), _ = jax.lax.scan(partial(self._tick, a), (state, actions, no_events(n)), None, length=self.cfg.environment.episode.action_repeat)
        state = state._replace(step=state.step + 1, prev_action=actions.astype(jnp.int32))

        terminated, truncated = self._is_over(state)
        done = terminated | truncated
        reward = self._reward(state, ev, done)
        phi1 = self._potential(state.pos, target, a) # before auto-reset
        shaping = self.cfg.environment.rewards.progress_weight * (self.cfg.train.ppo.gamma * phi1 - phi0)
        reward = reward + jnp.where(alive0 & state.alive, shaping, 0.0) # 0 for dead / passive agents
        info = {"events": ev, "score": state.score, "map_id": state.map_id} # values before auto-reset

        # auto-reset: finished episodes continue from a fresh state, on a map drawn with state.map_probs
        _, reset_state = self.reset(key, state.map_probs)
        state = jax.tree.map(lambda r, s: jnp.where(done, r, s), reset_state, state)
        return self.get_obs(state), state, reward, terminated, truncated, info

    def _is_over(self, state):
        """(terminated, truncated): score limit -> terminated, time limit -> truncated (B4, B5)."""
        ep = self.cfg.environment.episode
        terminated = jnp.array(False)
        if ep.score_limit is not None: # static config
            terminated = jnp.max(state.score) >= ep.score_limit
        truncated = (state.step >= ep.max_steps) & ~terminated
        return terminated, truncated

    def _reward(self, state, ev, done):
        rw = self.cfg.environment.rewards
        team, other = self.team, 1 - self.team
        team_cap = jnp.stack([jnp.any(ev.captured & (self.team == t)) for t in (0, 1)]).astype(jnp.float32)
        r = rw.capture_reward * (team_cap[team] - team_cap[other]) # zero-sum team reward
        r = r + rw.pickup_reward * ev.picked_up + rw.return_reward * ev.returned
        r = r + rw.tag_reward * ev.tagged_enemy + rw.carrier_tag_bonus * ev.tagged_carrier
        r = r + rw.collision_penalty * ev.collided # the weight is negative
        lead = jnp.sign(state.score[team] - state.score[other]).astype(jnp.float32)
        r = r + jnp.where(done, rw.win_reward * lead, 0.0) # win +, loss -, draw 0
        return r.astype(jnp.float32)

    # observation (SIM_CONTRACT v2)
    def get_obs(self, state: EnvState):
        """(N, obs_size) float32: rays (R * RAY_FEATURES) + self state (NUM_SELF)."""
        cfg, p = self.cfg, self.cfg.agent.perception
        n, team, other = self.num_agents, self.team, 1 - self.team
        f32 = jnp.float32
        radius = cfg.agent.body.radius_m
        arena = self.arena_of(state)
        ray_arena = arena
        if self.has_gates:
            segs, seg_mask = active_segments(arena, state.gate_u)
            ray_arena = arena._replace(segments=segs, segment_mask=seg_mask)

        # 1) rays: 3 groups (solid / flag / base), RAY_FEATURES values per ray
        seen = flag_visibility(state.flag_state, state.flag_carrier, n)
        hits = cast_rays(state.pos, state.heading_deg, state.alive, team, state.flag_pos, seen,
                         ray_arena, radius, p)
        rays = ray_features(hits, p.max_range_m).reshape(n, -1)

        # 2) self state (main's 9 values, B10)
        fwd, left, turn, fire = decode_actions(state.prev_action)
        own_base = arena.base[team] # (N, 3)
        in_own_base = jnp.linalg.norm(state.pos - own_base[:, :2], axis=-1) <= own_base[:, 2] + radius
        selfs = jnp.stack([
            fwd, left, turn, fire.astype(f32), # previous action
            carrying_mask(state.flag_state, state.flag_carrier, n).astype(f32),
            (state.flag_state[team] == HOME).astype(f32), # own flag at its stand
            (state.flag_state[other] == HOME).astype(f32), # enemy flag at its stand
            in_own_base.astype(f32),
            jnp.clip(state.tag_cooldown / cfg.agent.tagger.cooldown_s, 0.0, 1.0),
        ], axis=-1)
        return jnp.concatenate([rays, selfs], axis=-1).astype(f32)
    
    def _progress_target(self, state, arena):
        """(N, 2) target per agent: enemy flag if not carrying, own base if carrying."""
        carrying = carrying_mask(state.flag_state, state.flag_carrier, self.num_agents)
        enemy_flag = state.flag_pos[1 - self.team]
        own_base = arena.base[self.team, :2]
        return jnp.where(carrying[:, None], own_base, enemy_flag)
    
    def _potential(self, pos, target, arena):
        """Phi = -distance / map diagonal, in [-1, 0]."""
        return -jnp.linalg.norm(pos - target, axis=-1) / jnp.linalg.norm(arena.size)


