"""Measured robot-only plant and matching predictive safety predicates."""
import mujoco
import jax
import jax.numpy as jnp
import numpy as np

from ..scene import make_model
from ..collision import CollisionModel, NativeEnvelopes
from ..design import _tool_geometry, _tool_edge_clearance
from ..native_feedback import NativeFeedback
from ..manipulation_training import NativeBatch as ContactBatch


def names(config):
    goals = tuple(config['target_names'])
    return ('S', *goals, *(f'outside_{n}' for n in goals))


def stack(observations):
    return {k: jnp.asarray(np.stack([o[k] for o in observations]), jnp.float32)
            for k in ('q', 'dq', 'reference', 'previous_action', 'fingers', 'tcp')}


def tcp_clearance(config, tcp, xp=np):
    center = xp.asarray([o['center'] for o in config['obstacles']])
    half = xp.asarray([o['half_size'] for o in config['obstacles']])
    delta = xp.abs(tcp[..., None, :] - center) - half
    signed = xp.linalg.norm(xp.maximum(delta, 0.), axis=-1) + xp.minimum(xp.max(delta, axis=-1), 0.)
    return xp.min(signed, axis=-1) - config['tcp_safety_radius_m']


class MotionScene:
    def __init__(self, config, model=None, template=None):
        self.config = config
        self.model = make_model(config)[0] if model is None else model
        colors=[(.79,.61,.07,.45),(.18,.61,.76,.45),(.68,.38,.71,.45),(.21,.65,.49,.45),(.40,.48,.54,.45)]
        for name,color in zip(config['target_names'],colors):self.model.site_rgba[self.model.site('target_'+name).id]=color
        self.data = mujoco.MjData(self.model)
        self.dt = config['control_dt']
        self.substeps = round(self.dt / config['physics_dt'])
        self.limits = self.model.jnt_range[:7].copy()
        self.tool_vertices = _tool_geometry(self.model)
        self.finger_by_geom = np.full(self.model.ngeom, -1, np.int32)
        for i, body in enumerate(('left_finger', 'right_finger')):
            self.finger_by_geom[self.model.geom_bodyid == self.model.body(body).id] = i
        self.moving_geoms = self.model.body_weldid[self.model.geom_bodyid] != 0
        if template is None:
            geometry = config['collision_geometry']
            collision = CollisionModel(self.model, config['collision_margin'],
                mesh_refinement_pairs=geometry['convex_face_mesh_pairs'],
                world_refinement_meshes=geometry['convex_face_world_meshes'],
                convex_face_max_axes=geometry['convex_face_max_axes'])
            pairs = ([(collision.geom_ids[a], collision.geom_ids[b]) for a, b in collision.self_pairs]
                + [(collision.geom_ids[a], collision.world_geom_ids[b]) for a, b in collision.world_pairs])
            self.envelopes = NativeEnvelopes(self.model, pairs,
                geometry['convex_face_mesh_pairs'], geometry['convex_face_world_meshes'],
                convex_face_max_axes=geometry['convex_face_max_axes'])
        else:
            self.envelopes = template.envelopes
        self.model.geom_margin[:] = config['collision_margin']
        self.model.geom_gap[:] = config['collision_margin']
        self.reset()

    def reset(self, q=None):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = np.r_[self.config['home'] if q is None else q, .04, .04]
        mujoco.mj_forward(self.model, self.data)
        self.reference = np.clip(self.data.qpos[:7] + self.data.qfrc_bias[:7] / self.model.actuator_gainprm[:7, 0],
                                 self.limits[:, 0] + .01, self.limits[:, 1] - .01)
        self.last_velocity = np.zeros(7)
        self.data.ctrl[:] = np.r_[self.reference, 255.]
        self.minimum_safety = np.inf
        self.contacts = []
        return self.observe()

    def observe(self):
        d, c = self.data, self.config
        tcp = d.site('tcp').xpos.copy()
        ws, area = c['workspace'], c['operating_area']
        margins = [self.minimum_safety,
            np.min(self.envelopes.clearances(d)) - c['collision_margin'],
            tcp[2] - c['task']['tcp_height'][0], c['task']['tcp_height'][1] - tcp[2],
            np.min(tcp[:2] - ws['xy_min']), np.min(np.asarray(ws['xy_max']) - tcp[:2]),
            np.min(d.qpos[:7] - self.limits[:, 0]), np.min(self.limits[:, 1] - d.qpos[:7]),
            _tool_edge_clearance(d, self.tool_vertices, area) - area['tool_edge_margin'],
            tcp_clearance(c, tcp)]
        return dict(q=d.qpos[:7].copy(), dq=d.qvel[:7].copy(), reference=self.reference.copy(),
            previous_action=self.last_velocity.copy(), fingers=d.qpos[7:9].copy(), tcp=tcp,
            qpos=d.qpos.copy(), qvel=d.qvel.copy(), step_safety=float(min(margins)),
            contacts=list(self.contacts))


def measured(config, observations):
    tcp = np.stack([o['tcp'] for o in observations])
    distance = np.linalg.norm(tcp[:, None] - np.asarray(config['target_centers']), axis=-1)
    goals = (config['target_radius'] - distance) / config['task']['distance_scale']
    safety = np.asarray([o['step_safety'] for o in observations]) / config['task']['distance_scale']
    return np.concatenate((safety[:, None], goals, -goals), axis=-1).astype(np.float32)


class NativeBatch:
    """Native physical substeps; no payload, grasp, replay or IK dependency."""
    def __init__(self, config, count, threads=16):
        self.config = config
        first = MotionScene(config)
        self.envs = [first] + [MotionScene(config, first.model, first) for _ in range(count - 1)]
        self.model = first.model
        self.threads = min(count, threads)
        self.control = np.empty((count, first.substeps, self.model.nu))
        self.blend = np.arange(1, first.substeps + 1) / first.substeps
        # payload=-1 excludes no contact. Unused rigid-body snapshot columns
        # refer to the actual hand; there is no artificial body in the model.
        self.feedback = NativeFeedback(self.model, [e.data for e in self.envs], self.threads,
            self.model.site('tcp').id, self.model.body('hand').id, -1, self.model.geom('table').id,
            first.finger_by_geom, first.moving_geoms, config['collision_margin'])
        ContactBatch._cache_tool_points(self)

    def reset(self, rng=None, cases=None):
        if cases is None:
            jitter = self.config['tgpo']['initial_jitter_rad']
            cases = np.asarray(self.config['home']) + rng.uniform(-jitter, jitter, (len(self.envs), 7))
        return [e.reset(q) for e, q in zip(self.envs, cases)]

    def step(self, commands, geometry=True):
        c, first = self.config, self.envs[0]
        a = np.asarray(commands, float)
        if a.shape != (len(self.envs), 7) or not np.isfinite(a).all():
            raise ValueError('Expected finite batch of seven joint velocities')
        old = np.asarray([e.last_velocity for e in self.envs])
        velocity = np.clip(np.clip(a, -c['joint_speed_limit'], c['joint_speed_limit']),
                           old - c['joint_acceleration_limit'] * first.dt,
                           old + c['joint_acceleration_limit'] * first.dt)
        reference = np.asarray([e.reference for e in self.envs])
        q = np.asarray([e.data.qpos[:7] for e in self.envs])
        goal = np.clip(np.clip(reference + first.dt * velocity,
                              q - c['reference_error_limit'], q + c['reference_error_limit']),
                       first.limits[:, 0] + .01, first.limits[:, 1] - .01)
        self.control[:, :, :7] = reference[:, None] + self.blend[None, :, None] * (goal - reference)[:, None]
        self.control[:, :, 7] = 255.
        path = self.feedback.advance(self.control)
        offset = self.model.nq + self.model.nv
        tcp, qpos = path[:, :, offset:offset + 3], path[:, :, :self.model.nq]
        ws = c['workspace']
        low, high = c['task']['tcp_height']
        safety = np.minimum.reduce((path[:, :, -1], tcp[:, :, 2] - low, high - tcp[:, :, 2],
            np.min(tcp[:, :, :2] - ws['xy_min'], -1), np.min(np.asarray(ws['xy_max']) - tcp[:, :, :2], -1),
            np.min(qpos[:, :, :7] - first.limits[:, 0], -1),
            np.min(first.limits[:, 1] - qpos[:, :, :7], -1), tcp_clearance(c, tcp)))
        area = c['operating_area']
        bound = np.minimum(np.min(tcp[:, :, :2] - area['xy_min'], -1),
                           np.min(np.asarray(area['xy_max']) - tcp[:, :, :2], -1)) - .25
        worlds, ticks = np.nonzero(bound < safety)
        if len(worlds):
            rot = path[:, :, offset + 3:offset + 12].reshape(path.shape[:2] + (3, 3))
            edges = self.feedback.tool_plane_clearance(tcp[worlds, ticks], rot[worlds, ticks],
                qpos[worlds, ticks, 7:9], self.tool_base, self.tool_directions, area)
            safety[worlds, ticks] = np.minimum(safety[worlds, ticks], edges)
        result = []
        for i, env in enumerate(self.envs):
            env.reference, env.last_velocity = goal[i], velocity[i]
            env.minimum_safety = float(safety[i].min())
            env.contacts = [] if path[i, :, -1].min() >= -1e-8 else [dict(minimum_clearance_m=float(path[i, :, -1].min()))]
            if geometry:
                result.append(env.observe())
            else:
                d = env.data
                result.append(dict(q=d.qpos[:7].copy(), dq=d.qvel[:7].copy(), reference=env.reference.copy(),
                    previous_action=env.last_velocity.copy(), fingers=d.qpos[7:9].copy(),
                    tcp=d.site('tcp').xpos.copy(), step_safety=env.minimum_safety,
                    qpos=d.qpos.copy(), qvel=d.qvel.copy(), contacts=list(env.contacts)))
        return result
