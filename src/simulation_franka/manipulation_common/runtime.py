"""Shared custody predicates and process-local manipulation integration."""
import hashlib
from pathlib import Path
from ..task_contract import contact_gate

import jax.numpy as jnp
import numpy as np

from .. import manipulation as native
from .. import manipulation_control as control
from .. import manipulation_training as training
from .. import manipulation_study as study

_names = native.predicate_names
_scalar = native.measured_predicates
_batch = native.native_batch_predicates
_prediction = control.ManipulationPrediction
_planner = training.ManipulationTGPO
_hashes = study.source_hashes
_installed = False


def is_manipulation_common(config):
    return config.get("id") == "manipulation_common"


def predicate_names(config):
    names = _names(config)
    return names + ("transport_ok",) if is_manipulation_common(config) else names


def support_at_C(config, position, rotation, supported, *, xp=np):
    """Support certificate without requiring fingers to have finished opening.

    Placement additionally requires speed, release, finger opening and no
    finger contact. Those independent native tests remain unchanged.
    """
    m = config["manipulation"]
    center = xp.asarray(config["target_centers"][config["target_names"].index(m["place"])])
    xy = (m["placement_xy_tolerance_m"] - xp.linalg.norm(position[..., :2] - center[:2], axis=-1)) / config["task"]["distance_scale"]
    z = (m["placement_center_height_tolerance_m"] - xp.abs(position[..., 2] - center[2])) / .005
    cosine = np.cos(np.deg2rad(10))
    upright = (rotation[..., 2, 2] - cosine) / (1 - cosine)
    return xp.minimum(xp.minimum(xy, z), xp.minimum(upright, contact_gate(config, supported, xp=xp)))


def measured_predicates(config, observation):
    values = _scalar(config, observation)
    if not is_manipulation_common(config):
        return values
    support = support_at_C(config, observation["object_position"], observation["object_rotation"], observation["supported"])
    return np.r_[values, max(values[3], support)].astype(np.float32)


def native_batch_predicates(config, observations):
    values = _batch(config, observations)
    if not is_manipulation_common(config):
        return values
    array = lambda name: np.asarray([o[name] for o in observations])
    support = support_at_C(config, array("object_position"), array("object_rotation"), array("supported"))
    return np.concatenate((values, np.maximum(values[:, 3], support)[:, None]), axis=-1).astype(np.float32)


class ManipulationPrediction(_prediction):
    def predicates(self, observation):
        values = super().predicates(observation)
        if not is_manipulation_common(self.config):
            return values
        support = support_at_C(self.config, observation["object_position"], observation["object_rotation"], observation["supported"], xp=jnp)
        return jnp.concatenate((values, jnp.maximum(values[..., 3], support)[..., None]), axis=-1)


class ManipulationTGPO(_planner):
    """Time-grounded Gaussian policy for the manipulation task."""
    def __init__(self, config, model):
        super().__init__(config, model)
        self.inactive_times = {}
        for key, seconds in config['tgpo']['curriculum'].get('inactive_time_values_seconds_by_active_events', {}).items():
            count = int(key)
            values = np.asarray(seconds,float) / self.formula.dt
            if (not 0 < count < len(self.domain) or values.shape != (len(self.domain)-count,)
                    or not np.isfinite(values).all() or not np.allclose(values,np.rint(values),atol=1e-7,rtol=0)):
                raise ValueError('Inactive offline slots must be finite on-grid future times')
            values = np.rint(values).astype(np.int32)
            bounds = np.asarray(self.formula.event_domain)[count:]
            if (np.any(values < bounds[:,0]) or np.any(values > bounds[:,1])
                    or np.any(np.diff(values)<0) or values[0] < np.asarray(self.domain)[:count,1].max()):
                raise ValueError('Inactive prefix slots must preserve original domains and follow every active witness')
            self.inactive_times[count] = jnp.asarray(values)
        from .temporal import configure_event_tolerance
        configure_event_tolerance(self, config)

    def sampling_domain(self, active_events=None):
        domain = super().sampling_domain(active_events)
        # During base construction this method is not called; full/online
        # use with None never consults or changes inactive training slots.
        if active_events in self.inactive_times:
            values = self.inactive_times[active_events]
            domain = domain.at[active_events:].set(jnp.stack((values,values),axis=-1))
        return domain


def source_hashes():
    result = _hashes()
    root = Path(__file__).resolve().parent
    for path in sorted(root.glob("*.py")):
        result[str(path.relative_to(root.parent.parent))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def install():
    """Install only in a dedicated maze manipulation Python process, without editing cores."""
    global _installed
    if _installed:
        return
    training.predicate_names = predicate_names
    training.measured_predicates = measured_predicates
    training.native_batch_predicates = native_batch_predicates
    study.measured_predicates = measured_predicates
    study.source_hashes = source_hashes
    control.ManipulationPrediction = ManipulationPrediction
    training.ManipulationTGPO = ManipulationTGPO
    control.ManipulationTGPO = ManipulationTGPO
    from .training import NativeTrainer
    training.ManipulationTrainer = NativeTrainer
    from .control import ManipulationMPPI
    control.ManipulationMPPI = ManipulationMPPI
    study.ManipulationMPPI = ManipulationMPPI
    _installed = True
