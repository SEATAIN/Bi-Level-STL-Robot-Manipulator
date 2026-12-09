"""The shared robot-only native plant and the original maze predicates."""
import numpy as np
import jax.numpy as jnp

from ..reach_avoid.scene import MotionScene, NativeBatch, stack
from ..reach_avoid.scene import measured as motion_measured


NAMES = ('S', 'A', 'P', 'B', 'phase_guard')


def values(config, tcp, safety, xp=np):
    goals = (config['target_radius'] - xp.linalg.norm(
        tcp[..., None, :] - xp.asarray(config['target_centers']), axis=-1)) / config['task']['distance_scale']
    phase = config['task_spec']['predicates']['phase_guard']
    guard = (phase['offset'] - xp.sum(tcp*xp.asarray(phase['normal']), axis=-1)) / phase['scale']
    return xp.concatenate((safety[..., None], goals, guard[..., None]), axis=-1)


def measured(config, observations):
    native = motion_measured(config, observations)
    return values(config, np.stack([o['tcp'] for o in observations]), native[:, 0]).astype(np.float32)
