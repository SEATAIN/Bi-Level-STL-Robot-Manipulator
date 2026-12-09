"""Native plant and immutable controller construction for manipulation tasks."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .scene import ROOT
from .manipulation import ManipulationScene, measured_predicates
from .manipulation_training import NativeBatch, stack_observations
from .manipulation_control import ManipulationMPPI


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    return {str(p.relative_to(ROOT.parent)): sha(p)
            for p in sorted([*ROOT.glob("*.py"), *ROOT.glob("*.c")])}


def observation(o):
    return {k: jnp.asarray(v[0]) for k, v in stack_observations([o]).items()}


@lru_cache(maxsize=1)
def _episode_components(config_json, controller_type):
    """Reuse immutable models/functions, with fresh physical data per trial.

    The controller has no episode state: histories, certificates, controls
    and random keys are constructed inside run_episode on every call.
    Including the factory in the key also isolates diagnostic controllers.
    """
    config = json.loads(config_json)
    model = ManipulationScene(config).model
    controller = controller_type(config, model)
    advance = jax.jit(controller.formula.advance, static_argnames=("tolerance",))
    return model, controller, advance


class NativeSerialPlant:
    """Same native integration/evidence, with compiled substep feedback and SAT.

    The original NumPy envelope oracle and Python serial scene remain available
    for independent regression. Commands still come only from the controller.
    """
    def __init__(self, config, model=None):
        if config.get("manipulation_runtime", {}).get("finger_speed_m_s", .04) != .04:
            raise ValueError("The native batch plant requires the configured .04 m/s finger limit")
        self.batch = NativeBatch(config, 1, threads=1, model=model)
        self.env = self.batch.envs[0]
        self.model, self.data = self.env.model, self.env.data
        feedback = self.batch.feedback
        feedback.advance = feedback.advance_detailed
        self.env.envelopes.clearances = lambda data: feedback.envelope_clearances(self.env.envelopes, data)

    def reset(self, q=None, object_xy_offset=None):
        return self.env.reset(q, object_xy_offset)

    def step(self, action):
        # Match the original serial plant's float64 command conversion before
        # applying identical speed, acceleration and reference-error limits.
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (8,) or not np.isfinite(action).all():
            raise ValueError("Expected seven joint velocities and one gripper command, all finite")
        result = self.batch.step(action[None, :])[0]
        self.env.forbidden = list(self.batch.feedback.last_forbidden_contacts)
        result["forbidden_contacts"] = list(self.env.forbidden)
        return result
