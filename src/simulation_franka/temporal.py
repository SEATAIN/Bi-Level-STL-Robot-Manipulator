"""Bounded F/G/strong-Until evaluation with a witness-inclusive left prefix."""
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np


class History(NamedTuple):
    step: object
    scores: object
    prefix: object
    grounded: object


class BoundedFormula:
    def __init__(self, clauses, dt, horizon, predicate_names):
        self.clauses = clauses
        self.dt = float(dt)
        self.horizon = self._index(horizon)
        self.names = tuple(predicate_names)
        self.windows = np.asarray([[self._index(t) for t in c["interval"]] for c in clauses], np.int32)
        self.ops = tuple(c["op"] for c in clauses)
        self.event_indices = tuple(i for i, op in enumerate(self.ops) if op != "G")
        self.event_domain = self.windows[list(self.event_indices)]
        if not len(clauses) or any(op not in ("F", "G", "U") for op in self.ops):
            raise ValueError("Only a nonempty conjunction of bounded F/G/U is supported")
        if np.any(self.windows[:, 0] < 0) or np.any(self.windows[:, 1] > self.horizon) or np.any(self.windows[:, 0] > self.windows[:, 1]):
            raise ValueError("Clause windows must lie inside the full task horizon")
        self.right = [self._atoms(c["right"] if c["op"] == "U" else c["predicate"]) for c in clauses]
        self.left = [self._atoms(c["left"]) if c["op"] == "U" else () for c in clauses]

    def _index(self, t):
        raw = float(t) / self.dt
        if not np.isclose(raw, round(raw), atol=1e-7, rtol=0):
            raise ValueError("All bounds must align with the sampling grid")
        return round(raw)

    def _atoms(self, expression):
        atoms = tuple(s.strip() for s in expression.split("&"))
        if any(s not in self.names for s in atoms):
            raise ValueError(f"Unknown predicate in {expression!r}")
        return tuple(self.names.index(s) for s in atoms)

    def empty(self, batch_shape=()):
        scores = jnp.asarray([jnp.inf if op == "G" else -jnp.inf for op in self.ops], jnp.float32)
        return History(jnp.full(batch_shape, -1, jnp.int32),
                       jnp.broadcast_to(scores, batch_shape + scores.shape),
                       jnp.full(batch_shape + (len(self.ops),), jnp.inf),
                       jnp.zeros(batch_shape + (len(self.event_indices),), bool))

    def advance(self, history, values, allocation=None, tolerance=0):
        step = history.step + 1
        scores, prefix = [], []
        for i, op in enumerate(self.ops):
            a, b = self.windows[i]
            h = jnp.min(values[..., self.right[i]], axis=-1)
            p = history.prefix[..., i]
            if op == "U":
                p = jnp.minimum(p, jnp.where(step >= a, jnp.min(values[..., self.left[i]], axis=-1), jnp.inf))
                h = jnp.minimum(h, p)
            active = (step >= a) & (step <= b)
            score = (jnp.minimum(history.scores[..., i], jnp.where(active, h, jnp.inf)) if op == "G"
                     else jnp.maximum(history.scores[..., i], jnp.where(active, h, -jnp.inf)))
            scores.append(score)
            prefix.append(p)
        grounded = history.grounded
        if allocation is not None:
            for k, i in enumerate(self.event_indices):
                a, b = self.windows[i]
                h = jnp.min(values[..., self.right[i]], axis=-1)
                if self.ops[i] == "U":
                    h = jnp.minimum(h, prefix[i])
                eligible = ((step >= jnp.maximum(a, allocation[..., k] - tolerance))
                            & (step <= jnp.minimum(b, allocation[..., k] + tolerance)))
                grounded = grounded.at[..., k].set(grounded[..., k] | (eligible & (h >= 0)))
        return History(step, jnp.stack(scores, -1), jnp.stack(prefix, -1), grounded)

    def offline(self, trace):
        """Independent NumPy, no streaming accumulator or chosen time allocation."""
        trace = np.asarray(trace, float)
        if trace.shape != (self.horizon + 1, len(self.names)) or not np.isfinite(trace).all():
            raise ValueError("Original-formula acceptance requires a complete finite trace including t=0")
        scores = []
        for i, (c, op) in enumerate(zip(self.clauses, self.ops)):
            a, b = self.windows[i]
            right = np.min(trace[:, self.right[i]], axis=-1)
            if op == "U":
                left = np.min(trace[a:b + 1, self.left[i]], axis=-1)
                scores.append(float(np.max(np.minimum(np.minimum.accumulate(left), right[a:b + 1]))))
            elif op == "F":
                scores.append(float(np.max(right[a:b + 1])))
            else:
                scores.append(float(np.min(right[a:b + 1])))
        return {"rho": float(min(scores)), "success": bool(min(scores) >= 0), "clause_rho": scores}
