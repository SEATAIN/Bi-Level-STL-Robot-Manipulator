"""Differentiable Panda FK from compiled MJCF constants; no MuJoCo in the hot path.

Frame convention: world coordinates, rotation matrices map local vectors to world.
Input q has shape (..., 7); fingers has shape (..., 2), defaulting to open (0.04 m).
"""
from typing import NamedTuple

from jax import Array
import jax.numpy as jnp
import numpy as np


class Poses(NamedTuple):
    positions: Array  # (..., 12, 3)
    rotations: Array  # (..., 12, 3, 3)

    @property
    def tcp_position(self):
        return self.positions[..., -1, :]

    @property
    def tcp_rotation(self):
        return self.rotations[..., -1, :, :]


class PandaKinematics:
    frame_names = tuple(f"link{i}" for i in range(8)) + ("hand", "left_finger", "right_finger", "tcp")

    def __init__(self, model):
        """Read the model once, without using its FK results as predictions."""
        import mujoco

        self.body_ids = tuple(model.body(name).id for name in self.frame_names[:-1])
        self.site_id = model.site("tcp").id
        if model.site_bodyid[self.site_id] != model.body("hand").id:
            raise ValueError("Expected TCP on the hand")
        joint_names = tuple(f"joint{i}" for i in range(1, 8)) + ("finger_joint1", "finger_joint2")
        joint_ids = tuple(model.joint(name).id for name in joint_names)
        self.qpos_indices = np.asarray([model.jnt_qposadr[j] for j in joint_ids])
        self.dof_indices = np.asarray([model.jnt_dofadr[j] for j in joint_ids])
        self.joint_limits = model.jnt_range[list(joint_ids)].copy()

        def rotation(quaternion):
            matrix = np.empty(9)
            mujoco.mju_quat2Mat(matrix, quaternion)
            return matrix.reshape(3, 3)

        self.nodes = []
        for index, body_id in enumerate(self.body_ids):
            parent_id = int(model.body_parentid[body_id])
            parent = -1 if parent_id == 0 else self.body_ids.index(parent_id)
            if parent >= index:
                raise ValueError("Robot bodies must be in parent-first order")
            count = int(model.body_jntnum[body_id])
            if count > 1:
                raise ValueError("Only one joint per Panda body is supported")
            joint = None
            if count:
                jid = int(model.body_jntadr[body_id])
                slot = joint_ids.index(jid)
                kind = int(model.jnt_type[jid])
                expected = mujoco.mjtJoint.mjJNT_HINGE if slot < 7 else mujoco.mjtJoint.mjJNT_SLIDE
                if kind != expected:
                    raise ValueError("Unexpected Panda joint type")
                axis = model.jnt_axis[jid].copy()
                x, y, z = axis
                skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
                joint = (slot, kind == mujoco.mjtJoint.mjJNT_HINGE, axis, skew, model.jnt_pos[jid].copy(),
                         float(model.qpos0[model.jnt_qposadr[jid]]))
            self.nodes.append((parent, model.body_pos[body_id].copy(), rotation(model.body_quat[body_id]), joint))
        self.tcp_parent = self.body_ids.index(int(model.site_bodyid[self.site_id]))
        self.tcp_offset = model.site_pos[self.site_id].copy()
        self.tcp_orientation = rotation(model.site_quat[self.site_id])

    def forward(self, q, fingers=None):
        """Return all body and TCP poses. Compatible with jit, vmap and autodiff."""
        q = jnp.asarray(q)
        if q.ndim < 1 or q.shape[-1] != 7:
            raise ValueError("q must have shape (..., 7)")
        if not jnp.issubdtype(q.dtype, jnp.floating):
            q = q.astype(jnp.float32)
        fingers = jnp.asarray((.04, .04) if fingers is None else fingers, dtype=q.dtype)
        if fingers.ndim < 1 or fingers.shape[-1] != 2:
            raise ValueError("fingers must have shape (..., 2)")
        fingers = jnp.broadcast_to(fingers, q.shape[:-1] + (2,))
        coordinates = jnp.concatenate((q, fingers), axis=-1)
        eye = jnp.eye(3, dtype=q.dtype)
        world_position = jnp.zeros(q.shape[:-1] + (3,), dtype=q.dtype)
        world_rotation = jnp.broadcast_to(eye, q.shape[:-1] + (3, 3))
        positions, rotations = [], []
        for parent, offset, orientation, joint in self.nodes:
            parent_p = world_position if parent == -1 else positions[parent]
            parent_r = world_rotation if parent == -1 else rotations[parent]
            p = parent_p + jnp.einsum("...ij,j->...i", parent_r, jnp.asarray(offset, dtype=q.dtype), precision="highest")
            r = jnp.matmul(parent_r, jnp.asarray(orientation, dtype=q.dtype), precision="highest")
            if joint is not None:
                slot, is_hinge, axis, skew, anchor, reference = joint
                value = coordinates[..., slot] - reference
                if is_hinge:
                    axis = jnp.asarray(axis, dtype=q.dtype)
                    c, s = jnp.cos(value)[..., None, None], jnp.sin(value)[..., None, None]
                    motion = c * eye + (1 - c) * jnp.outer(axis, axis) + s * jnp.asarray(skew, dtype=q.dtype)
                    anchor = jnp.asarray(anchor, dtype=q.dtype)
                    shift = anchor - jnp.einsum("...ij,j->...i", motion, anchor, precision="highest")
                    p = p + jnp.einsum("...ij,...j->...i", r, shift, precision="highest")
                    r = jnp.matmul(r, motion, precision="highest")
                else:  # prismatic finger joint, axis expressed in body coordinates
                    p = p + jnp.einsum("...ij,j->...i", r, jnp.asarray(axis, dtype=q.dtype), precision="highest") * value[..., None]
            positions.append(p)
            rotations.append(r)
        tcp_p = positions[self.tcp_parent] + jnp.einsum(
            "...ij,j->...i", rotations[self.tcp_parent], jnp.asarray(self.tcp_offset, dtype=q.dtype), precision="highest")
        tcp_r = jnp.matmul(rotations[self.tcp_parent], jnp.asarray(self.tcp_orientation, dtype=q.dtype), precision="highest")
        return Poses(jnp.stack(positions + [tcp_p], axis=-2), jnp.stack(rotations + [tcp_r], axis=-3))
