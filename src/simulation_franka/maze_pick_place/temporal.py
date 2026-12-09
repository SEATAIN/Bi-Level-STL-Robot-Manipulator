"""Current-goal temporal certificates; independent STL truth stays exact."""
import jax.numpy as jnp

from ..temporal import History
from ..manipulation_common.temporal import EventToleranceFormula


class CurrentGoalToleranceFormula(EventToleranceFormula):
    """Keep TGPO's current-subgoal order inside overlapping tolerance windows.

    A future region visited before the current certificate cannot be stored
    and credited retroactively. Only one current goal can advance per sample.
    Scores and Until-prefix minima retain the original STL semantics.
    """

    def advance(self, history, values, allocation=None, tolerance=0):
        result=super().advance(history,values,allocation=None,tolerance=tolerance)
        if allocation is None:return result
        previous=jnp.cumprod(history.grounded.astype(jnp.int32),axis=-1).astype(bool)
        current=jnp.sum(previous.astype(jnp.int32),axis=-1)
        grounded=previous
        for k,i in enumerate(self.event_indices):
            a,b=self.windows[i]
            value=jnp.min(values[...,self.right[i]],axis=-1)
            if self.ops[i]=='U':value=jnp.minimum(value,result.prefix[...,i])
            eligible=((result.step>=jnp.maximum(a,allocation[...,k]-self.tolerances[k]))
                      &(result.step<=jnp.minimum(b,allocation[...,k]+self.tolerances[k])))
            grounded=grounded.at[...,k].set(previous[...,k]|((current==k)&eligible&(value>=0)))
        return History(result.step,result.scores,result.prefix,grounded)
