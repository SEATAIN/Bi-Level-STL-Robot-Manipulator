"""Control."""
import numpy as np
import jax
import jax.numpy as jnp

from ..manipulation_control import ManipulationMPPI as _BaseMPPI
from ..mppi import relaxation


def diagonal_importance_control_cost(nominal, perturbation, temperature,
                                    variance, exploration):
    """Eq.7 with R=lambda*diag(variance)^-1, before time/action reduction."""
    gamma = (exploration - 1) / (2 * exploration)
    integrand = (gamma * perturbation ** 2 + nominal * perturbation
                 + .5 * nominal ** 2)
    return temperature * jnp.sum(integrand / variance, axis=(-2, -1))


class ManipulationMPPI(_BaseMPPI):
    def __init__(self, config, model):
        self.manipulation_common = config.get('id') == 'manipulation_common'
        penalty = config['bilevel']['penalty']
        cap = penalty.get('backup_cap', penalty['cap'])
        if (isinstance(cap, (bool, np.bool_))
                or not isinstance(cap, (int, float, np.integer, np.floating))
                or not np.isfinite(cap) or cap <= 0):
            raise ValueError('The paper F-compensation saturation cap must be positive and finite')
        if self.manipulation_common:
            margin, steady = penalty['margin'], penalty['goal_steady']
            if (isinstance(margin, (bool, np.bool_))
                    or not isinstance(margin, (int, float, np.integer, np.floating))
                    or not np.isfinite(margin) or margin < 0
                    or isinstance(steady, (bool, np.bool_))
                    or not isinstance(steady, (int, float, np.integer, np.floating))
                    or not np.isfinite(steady) or steady <= margin):
                raise ValueError('Paper flags require finite r_i >= 0 and goal_steady > r_i')
        self.backup_cap = float(cap)
        self.separate_backup_cap = self.manipulation_common and self.backup_cap != penalty['cap']
        self.diagonal_std = None
        if 'noise_std_by_action' in config['bilevel']:
            std = np.asarray(config['bilevel']['noise_std_by_action'])
            if (not self.manipulation_common or std.shape != (8,) or std.dtype.kind not in 'iuf'
                    or not np.isfinite(std).all() or np.any(std <= 0)):
                raise ValueError('maze manipulation diagonal Gaussian requires eight positive finite standard deviations')
            self.diagonal_std = jnp.asarray(std, jnp.float32)
        super().__init__(config, model)

    def _cost(self, obs, history, flags, allocation, initial_values, offset,
              raw, nominal, temperature, variance):
        if jnp.ndim(variance) == 0:
            return super()._cost(obs, history, flags, allocation, initial_values,
                                 offset, raw, nominal, temperature, variance)
        # The inherited rollout/logic is exact; zero temperature removes its
        # scalar R contribution. Add the same Eq.7 with diagonal R instead.
        state_cost = super()._cost(obs, history, flags, allocation, initial_values,
                                   offset, raw, nominal, 0., 1.)
        correction = diagonal_importance_control_cost(
            nominal, raw - nominal, temperature, variance,
            self.config['bilevel']['exploration'])
        return state_cost + correction

    def _solve(self, obs, history, flags, allocation, initial_values, offset,
               nominal, key):
        if self.diagonal_std is None:
            return super()._solve(obs, history, flags, allocation, initial_values,
                                  offset, nominal, key)
        cfg = self.config['bilevel']

        def iteration(i, carry):
            mean, key = carry
            key, kn = jax.random.split(key)
            temperature = cfg['temperature'] * cfg['shrink'] ** i
            std = self.diagonal_std * cfg['shrink'] ** (i / 2)
            epsilon = std * jax.random.normal(kn, (self.k, self.h, 8))
            costs = self._cost(obs, history, flags, allocation, initial_values,
                               offset, mean + epsilon, mean, temperature, std ** 2)
            weights = jax.nn.softmax(-(costs - costs.min()) / temperature)
            return mean + jnp.sum(weights[:, None, None] * epsilon, 0), key

        chosen, key = jax.lax.fori_loop(0, cfg['iterations'], iteration,
                                       (nominal, key))
        return (chosen[0] * self.planner.speed,
                jnp.concatenate((chosen[1:], jnp.zeros((1, 8))), 0), key)

    def _advance_flags(self, flags, values, step, allocation, observed=False):
        # Eqs.22/25 use r_i for real history and sample-local history alike.
        # Original-formula acceptance still evaluates raw predicates at zero.
        return super()._advance_flags(flags, values, step, allocation,
                                      observed=False if self.manipulation_common else observed)

    def penalty(self, values, step, allocation, initial_values, flags):
        if not self.separate_backup_cap:
            return super().penalty(values, step, allocation, initial_values, flags)
        cfg = self.config['bilevel']['penalty']
        flags = self._advance_flags(flags, values, step, allocation)
        total = jnp.zeros(values.shape[:-1])
        for i, op in enumerate(self.formula.ops):
            a, b = self.formula.windows[i]
            h = jnp.min(values[..., self.formula.right[i]], -1)
            h0 = jnp.min(initial_values[..., self.formula.right[i]], -1) - self.initial_slacks[i]
            if op == 'G':
                gamma = relaxation(step, a, h0, cfg['guard_steady'])
                weight = cfg['safety_weight'] if self.formula.clauses[i]['predicate'] == 'S' else cfg['goal_weight']
                total -= weight * jnp.minimum(h - gamma, cfg['cap']) * (step <= b)
            else:
                k = self._event_lookup[i]
                critical = allocation[..., k]
                if op == 'U':
                    left = jnp.min(values[..., self.formula.left[i]], -1)
                    total -= cfg['safety_weight'] * jnp.minimum(left - cfg['guard_steady'], cfg['cap']) * (step <= critical)
                    b = critical
                fulfilled = flags.primary[..., k] | flags.backup[..., k]
                primary = (step <= critical) & ~fulfilled
                backup = (step > critical) & (step <= b) & ~fulfilled
                gamma = relaxation(step, critical, h0, cfg['goal_steady'])
                gamma_backup = relaxation(step, b, h0, cfg['goal_steady'])
                total -= cfg['goal_weight'] * jnp.minimum(h - gamma, cfg['cap']) * primary
                total -= cfg['backup_weight'] * jnp.minimum(h - gamma_backup, self.backup_cap) * backup
        return flags, total
