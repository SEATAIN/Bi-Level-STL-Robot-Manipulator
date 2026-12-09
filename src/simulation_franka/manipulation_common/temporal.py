"""Per-event windows for the paper's high-level tolerance relaxation.

Only high-level grounding windows vary. Original STL scores, Until prefixes,
predicate thresholds, task intervals and independent acceptance are inherited.
"""
import jax
import jax.numpy as jnp
import numpy as np

from ..temporal import BoundedFormula, History


class EventToleranceFormula(BoundedFormula):
    def __init__(self, clauses, dt, horizon, predicate_names, tolerances_seconds):
        super().__init__(clauses, dt, horizon, predicate_names)
        values = np.asarray(tolerances_seconds)
        if (values.shape != (len(self.event_indices),) or values.dtype.kind not in 'iuf'
                or not np.isfinite(values).all() or np.any(values < 0)):
            raise ValueError('One nonnegative finite tolerance is required per event')
        self.tolerances = tuple(self._index(value) for value in values)

    def advance(self, history, values, allocation=None, tolerance=0):
        result = super().advance(history, values, allocation=None, tolerance=tolerance)
        if allocation is None:
            return result
        grounded = history.grounded
        for k, i in enumerate(self.event_indices):
            a, b = self.windows[i]
            value = jnp.min(values[..., self.right[i]], axis=-1)
            if self.ops[i] == 'U':
                value = jnp.minimum(value, result.prefix[..., i])
            eligible = ((result.step >= jnp.maximum(a, allocation[..., k] - self.tolerances[k]))
                        & (result.step <= jnp.minimum(b, allocation[..., k] + self.tolerances[k])))
            grounded = grounded.at[..., k].set(grounded[..., k] | (eligible & (value >= 0)))
        return History(result.step, result.scores, result.prefix, grounded)


def configure_event_tolerance(planner, config):
    """Configure event tolerance."""
    if 'tolerance_seconds_by_event' not in config['tgpo']:
        return
    if config.get('id') != 'manipulation_common':
        raise ValueError('The per-event tolerance extension is scoped to maze manipulation')
    formula = EventToleranceFormula(
        config['task_spec']['clauses'], config['control_dt'], config['task']['horizon'],
        planner.formula.names, config['tgpo']['tolerance_seconds_by_event'])
    planner.formula = formula
    planner.advance = jax.jit(formula.advance, static_argnames=('tolerance',))
