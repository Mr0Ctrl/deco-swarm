import jax
import jax.numpy as jnp

from src.configs import ConfigError
from src.configs.arena import Arena
from src.configs.schema import Configs
from src.sim.collision import collide
from src.sim.kinematics import decode_actions, integrate
from src.sim.laser import respawn, tag
from src.sim.raycast import RAY_FEATURES, cast_rays, flag_visibility, ray_features
from src.sim.rules import apply_rules
from src.sim.state import BLUE, HOME, RED, EnvState, agent_team, carrying_mask, initial_state, no_events

# self state: prev action (4), carrying, own flag home, enemy flag home, in own base, cooldown
NUM_SELF = 9

class CTFEnv:
    """2-team CTF on one arena. Pure functions of (key, state, actions): jit/vmap from outside."""
    def __init__(self, cfg: Configs, arena: Arena):
        self.cfg = cfg
        self.arena = arena
        self.team_size = cfg.environment.episode.team_size
        self.num_agents = 2 * self.team_size
        self.agents = [f"red_{i}" for i in range(self.team_size)] + [f"blue_{i}" for i in range(self.team_size)]
        self.team = agent_team(self.num_agents)
        self.dt = 1.0 / cfg.simulation.physics.tick_hz
        p = cfg.agent.perception
        self.obs_size = p.ray_count * RAY_FEATURES + NUM_SELF
        self.action_dims = (3, 3, 3, 2)
        if int(arena.spawn_mask.sum(axis=1).min()) < self.team_size:
            raise ConfigError(f"arena has fewer spawns than team_size={self.team_size}")
        if cfg.agent.tagger.hits_to_tag != 1:
            raise ConfigError("agent.tagger.hits_to_tag: only 1 (single-hit tagging) is implemented")
        # respawn point: agent i of a team always comes back at that team's spawn i (C4)
        slot = jnp.arange(self.num_agents) % self.team_size
        self.home_pose = arena.spawns[self.team, slot] # (N, 3)
        ep = cfg.environment.episode
        if ep.opponents not in ("active", "none"):
            raise ConfigError(f"environment.episode.opponents: expected 'active' | 'none' got {ep.opponents!r}")
        # agents taking part in the match; the rest stay dead forever (1v0 tasks)
        self.in_play = (self.team == RED) | (ep.opponents == "active") # (N,) bool

    # reset
    def reset(self, key):
        pos, heading = [], []
        for t, k in enumerate(jax.random.split(key, 2)):
            mask = self.arena.spawn_mask[t]
            score = jnp.where(mask, jax.random.uniform(k, mask.shape), 2.0)   # invalid spawns sort last
            idx = jnp.argsort(score)[: self.team_size]
            pos.append(self.arena.spawns[t, idx, :2])
            heading.append(self.arena.spawns[t, idx, 2])
        state = initial_state(jnp.concatenate(pos), jnp.concatenate(heading), self.arena.flag_stand)._replace(alive=self.in_play)
        return self.get_obs(state), state
    
    # step
    def _tick(self, carry, _):
        """One physics tick: timers/respawn -> move -> collide -> laser -> flag rules."""
        state, actions, ev = carry
        body, tagger, rules = self.cfg.agent.body, self.cfg.agent.tagger, self.cfg.environment.rules
        a = self.arena
        if tagger.enabled: # static config: with the laser off nobody dies, so skip it all
            state = state._replace(tag_cooldown=jnp.maximum(state.tag_cooldown - self.dt, 0.0))
            state = respawn(state, self.home_pose, self.dt)
            state = state._replace(alive=state.alive & self.in_play)

        pos, heading = integrate(state.pos, state.heading_deg, actions, state.alive, body, self.dt)
        pos, wall_hit = collide(pos, state.alive, body.radius_m, a.segments, a.segment_mask, self.cfg.simulation.physics.collision_iterations)
        state = state._replace(pos=pos, heading_deg=heading)

        new_ev = no_events(self.num_agents)._replace(collided=wall_hit)
        if tagger.enabled:
            fire = decode_actions(actions)[3]
            state, (tagged_enemy, tagged_carrier, got_tagged) = tag(
                state, fire, self.team, a.segments, a.segment_mask, body.radius_m, tagger, rules)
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
        target = self._progress_target(state) # fixed for the whole step (no jump on pickup)
        phi0, alive0 = self._potential(state.pos, target), state.alive
        state = state._replace(beam_fired=jnp.zeros(n, bool), beam_end=state.pos) # beams of this step only
        (state, _, ev), _ = jax.lax.scan(self._tick, (state, actions, no_events(n)), None, length=self.cfg.environment.episode.action_repeat)
        state = state._replace(step=state.step + 1, prev_action=actions.astype(jnp.int32))

        terminated, truncated = self._is_over(state)
        done = terminated | truncated
        reward = self._reward(state, ev, done)
        phi1 = self._potential(state.pos, target) # before auto-reset
        shaping = self.cfg.environment.rewards.progress_weight * (self.cfg.train.ppo.gamma * phi1 - phi0)
        reward = reward + jnp.where(alive0 & state.alive, shaping, 0.0) # 0 for dead / passive agents
        info = {"events": ev, "score": state.score} # values before auto-reset

        # auto-reset: finished episodes continue from a fresh state
        _, reset_state = self.reset(key)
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

        # 1) rays: 3 groups (solid / flag / base), RAY_FEATURES values per ray
        seen = flag_visibility(state.flag_state, state.flag_carrier, n)
        hits = cast_rays(state.pos, state.heading_deg, state.alive, team, state.flag_pos, seen,
                         self.arena, radius, p)
        rays = ray_features(hits, p.max_range_m).reshape(n, -1)

        # 2) self state (main's 9 values, B10)
        fwd, left, turn, fire = decode_actions(state.prev_action)
        own_base = self.arena.base[team] # (N, 3)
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
    
    def _progress_target(self, state):
        """(N, 2) target per agent: enemy flag if not carrying, own base if carrying."""
        carrying = carrying_mask(state.flag_state, state.flag_carrier, self.num_agents)
        enemy_flag = state.flag_pos[1 - self.team]
        own_base = self.arena.base[self.team, :2]
        return jnp.where(carrying[:, None], own_base, enemy_flag)
    
    def _potential(self, pos, target):
        """Phi = -distance / map diagonal, in [-1, 0]."""
        return -jnp.linalg.norm(pos - target, axis=-1) / jnp.linalg.norm(self.arena.size)


