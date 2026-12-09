"""Use the same PPO/sampler/MPPI methods; adapt the maze's observed history."""
import jax
import jax.numpy as jnp
import numpy as np

from ..reach_avoid.control import Prediction as MotionPrediction, TGPO as MotionTGPO, MPPI as MotionMPPI
from ..maze_pick_place.temporal import CurrentGoalToleranceFormula
from ..temporal import History
from ..mppi import relaxation
from .scene import NAMES, values


def progress(h):
    # Reach P is followed by G[22,24]P: the current goal remains P until24s.
    done = h.grounded & (h.step[..., None] >= jnp.asarray([0, 480, 800]))
    return jnp.sum(jnp.cumprod(done.astype(jnp.int32), axis=-1), axis=-1)


class Formula(CurrentGoalToleranceFormula):
    def advance(self, history, values, allocation=None, tolerance=0):
        # The original F/G/Until scores use the unchanged shared evaluator.
        result = super().advance(history, values, allocation=None, tolerance=tolerance)
        if allocation is None:
            return result
        current = progress(history)
        grounded = history.grounded
        for k, i in enumerate(self.event_indices):
            a, b = self.windows[i]
            right = jnp.min(values[..., self.right[i]], axis=-1)
            if self.ops[i] == 'U':
                right = jnp.minimum(right, result.prefix[..., i])
            eligible = ((result.step >= jnp.maximum(a, allocation[..., k]-self.tolerances[k]))
                        & (result.step <= jnp.minimum(b, allocation[..., k]+self.tolerances[k])))
            grounded = grounded.at[..., k].set(history.grounded[..., k] | ((current == k) & eligible & (right >= 0)))
        return History(result.step, result.scores, result.prefix, grounded)


class Prediction(MotionPrediction):
    def __init__(self, config, model):
        super().__init__(config, model)
        # Batch size changes GPU memory/launches, never geometry or cost rules.
        self.collision.chunk_size=config['collision_geometry'].get('chunk_size',512)

    def predicates(self, o):
        base = super().predicates(o)
        return values(self.config, self.kinematics.forward(o['q'], o['fingers']).tcp_position, base[..., 0], jnp)


class TGPO(MotionTGPO):
    def __init__(self, config, model):
        # MotionTGPO's initialization only differs in predicate names/formula.
        resolved = dict(config)
        resolved['task_spec'] = dict(config['task_spec'])
        resolved['task_spec']['clauses'] = [dict(c, left='outside_A') if c['op']=='U' else c for c in config['task_spec']['clauses']]
        super().__init__(resolved, model)
        self.config = config
        self.formula = Formula(config['task_spec']['clauses'], config['control_dt'],
            config['task']['horizon'], NAMES, config['tgpo']['tolerance_seconds_by_event'])
        self.domain = jnp.asarray(self.formula.event_domain)
        self.advance = jax.jit(self.formula.advance, static_argnames=('tolerance',))

    def _features(self, o, h, times):
        """Encode the measured state, goal geometry and temporal progress."""
        bounded = lambda a: jnp.nan_to_num(jnp.clip(a, -10, 10), nan=-10.)/10
        goals = (self.config['target_radius']-jnp.linalg.norm(self.targets-o['tcp'][..., None, :], axis=-1))/self.config['task']['distance_scale']
        p = progress(h)
        invariant = jnp.stack((jnp.full_like(h.step, jnp.inf, dtype=jnp.float32), h.scores[..., 3], h.scores[..., 5]), -1)
        reached = h.scores[..., jnp.asarray([1, 2, 4])]
        best = jnp.minimum(reached, invariant)
        safety = h.scores[..., 0]
        joint_margin = jnp.min(jnp.minimum(o['q']-self.limits[:,0],self.limits[:,1]-o['q']),axis=-1)/self.config['task']['joint_scale']
        # S retains the full invariant history. Joint-limit feedback is a
        # distinct measured current-state feature, never a second copy of S.
        minimum = jnp.stack((safety, joint_margin), -1)
        chi = minimum >= 0
        active_hold = (p == 1) & (h.step >= 440) & (h.step <= 480) & (goals[..., 1] >= 0)
        hold = jnp.where(active_hold, h.step-440+1, jnp.where((p == 2) & (h.step >= 720) & (goals[..., 2] >= 0), h.step-720+1, 0))
        certificate = jnp.take_along_axis(h.grounded, jnp.minimum(p, 2)[..., None], -1)[..., 0].astype(jnp.float32)
        phase = h.prefix[..., 1]
        return jnp.concatenate((2*(o['q']-self.limits[:,0])/(self.limits[:,1]-self.limits[:,0])-1,
            (o['reference']-o['q'])/self.config['reference_error_limit'], o['previous_action']/self.speed,
            h.step[...,None]/self.formula.horizon, times/self.formula.horizon,
            p[...,None]/3, p[...,None]/3, hold[...,None]/80, certificate[...,None]/2,
            chi.astype(jnp.float32), bounded(goals), bounded(best), bounded(minimum),
            bounded(phase[...,None]), bounded(reached), bounded(invariant), h.grounded.astype(jnp.float32),
            jnp.ones_like(h.step[...,None],jnp.float32), ((self.targets-o['tcp'][...,None,:])/.5).reshape(o['q'].shape[:-1]+(9,)),
            jnp.full_like(h.step[...,None], self.config['target_radius']/.5, dtype=jnp.float32),
            (times-h.step[...,None])/self.formula.horizon),-1)


class MPPI(MotionMPPI):
    def __init__(self, config, model):
        from ..manipulation_control import predicate_initial_slacks
        self.config = config
        self.planner, self.predictor = TGPO(config, model), Prediction(config, model)
        self.formula = self.planner.formula
        self.initial_slacks = jnp.asarray(predicate_initial_slacks(config))
        self.h, self.k = config['bilevel']['horizon_steps'], config['bilevel']['samples']
        self.substeps = round(config['tgpo']['policy_dt']/config['control_dt'])
        assert self.substeps == 1 and config['bilevel']['reference_fallback'] == 'none'
        assert all(config['bilevel'].get(k,0)==0 for k in ('noise_correlation','distance_weight','slew_weight'))
        assert not any(config['bilevel'].get(k,False) for k in ('hard_candidate_filter','weighted_mean_replacement'))
        self._event_lookup = {i:k for k,i in enumerate(self.formula.event_indices)}
        self.solve, self.reference = jax.jit(self._solve), jax.jit(self._reference)
        self.advance_flags = jax.jit(self._advance_flags)

    def penalty(self, values, step, allocation, initial_values, flags):
        """Same Eqs15--25, with optional predicate-specific S parameters.

        The manuscript assigns gamma_mu and saturation bbar_i separately.
        With no S override, return the shared implementation bit for bit.
        An initial-state choice of gamma_S,infinity is anchored ONCE by the
        immutable initial_values, just like gamma_mu,0; it is no new action,
        additional state-dependent policy or candidate filter.
        """
        flags,total=super().penalty(values,step,allocation,initial_values,flags)
        p=self.config['bilevel']['penalty']
        if 'safety_steady_fraction' not in p and 'safety_cap' not in p:
            return flags,total
        for i,clause in enumerate(self.formula.clauses):
            if clause['op']!='G' or clause.get('predicate')!='S':continue
            a,b=self.formula.windows[i]
            h=jnp.min(values[...,self.formula.right[i]],axis=-1)
            initial=jnp.min(initial_values[...,self.formula.right[i]],axis=-1)
            h0=initial-self.initial_slacks[i]
            steady=p['guard_steady']
            if 'safety_steady_fraction' in p:
                steady=jnp.minimum(p['safety_steady_max'],p['safety_steady_fraction']*jnp.maximum(initial,0.))
            before=relaxation(step,a,h0,p['guard_steady'])
            after=relaxation(step,a,h0,steady)
            # Replace this one existing primitive algebraically; every other
            # shared term and the primary/backup history remain unchanged.
            total+=p['safety_weight']*(jnp.minimum(h-before,p['cap'])-
                jnp.minimum(h-after,p.get('safety_cap',p['cap'])))*(step<=b)
        return flags,total
