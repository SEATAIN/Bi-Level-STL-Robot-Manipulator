"""Time-grounded PPO on native MuJoCo contact dynamics.

The high-level method is TGPO's augmented state, uniform/MH/elite time sampling,
and PPO with the manuscript's distance/progress/success/invariance/terminal-rho
reward. Task-prefix curriculum is offline only. Every action, including the
finger action, comes from the actor. No IK, witness, replay, expert action,
kinematic payload attachment, or online stage executor is imported here.
"""
from .task_contract import finger_table_margin
import csv
import hashlib
import json
import os
from pathlib import Path
import zipfile

from flax import linen as nn, serialization
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import optax
from scipy.spatial import ConvexHull

from .manipulation import ManipulationScene, PREDICATES, native_batch_predicates, finger_reference_velocity, target_roles, predicate_names
from .native_feedback import NativeFeedback
from .temporal import BoundedFormula
from .tgpo import (Critic, gaussian_log_prob, generalized_advantage, discrete_metropolis_hastings,
                   ordered_discrete_uniform, ordered_time_mask)


REWARD_REVISION = "time-grounded"
VALIDATION_REVISION = "critic-selected-pose"
FEEDBACK_REVISION = "native-substep-evidence"
SAMPLER_REVISION = "ordered-active-times"


def rho_ranked_elites(elite_times, elite_scores, times, rho):
    """Paper Algorithm 1: retain top-K actual STL scores, including failures."""
    all_times = jnp.concatenate((elite_times, times))
    scores, indices = jax.lax.top_k(jnp.concatenate((elite_scores, jnp.asarray(rho))), len(elite_scores))
    return all_times[indices], scores


def grounded_progress(history, active_events):
    """Sequential subgoal certificates, not a count of unordered future events."""
    flags = np.asarray(history.grounded)[..., :active_events]
    return np.cumprod(flags.astype(np.int32), axis=-1).sum(-1)


def completion_bonus(history, rho, active_events, weight):
    """Eq. (4)/car Rsucc is stepwise; only Rrob is terminal."""
    return weight * ((np.asarray(rho) >= 0) & (grounded_progress(history, active_events) == active_events))


def placement_completion_start_step(config, stage):
    """Delay only offline placement-prefix Rsucc until stable_D is observed.

    A four-event placement lesson cannot claim completion before the delayed
    G window begins. The native lesson retains G through the full55s horizon. The complete
    five-event task and transport lessons retain the original paper reward.
    """
    if stage.get("active_events") != 4 or "placement_transport_radius_m" in stage:
        return 0
    stable = [c for c in config["task_spec"]["clauses"]
              if c["op"] == "G" and c.get("predicate") == "stable_" + config["manipulation"]["place"]]
    if len(stable) != 1:
        raise ValueError("A placement prefix requires one stable_D invariance window")
    start = float(stable[0]["interval"][0])
    if stage["horizon_seconds"] < start:
        return 0
    step = start / float(config["control_dt"])
    if not np.isfinite(step) or step < 0 or not np.isclose(step, round(step), atol=1e-7, rtol=0):
        raise ValueError("The placement completion boundary must align with the control grid")
    return round(step)


def balanced_minibatches(indices, maximum_size):
    """Use every real transition once, without a small noisy final shard."""
    return np.array_split(indices, max(1, int(np.ceil(len(indices) / maximum_size))))


def append_training_record(path, record):
    """Append a training record, extending optional diagnostic columns."""
    fields = list(record)
    if path.exists() and path.stat().st_size:
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            previous = list(reader.fieldnames)
            fields = previous + [name for name in fields if name not in previous]
            if fields != previous:
                rows = list(reader)
                if any(None in row for row in rows):
                    raise ValueError("Malformed training CSV rows")
        if fields != previous:
            temporary = path.with_name(".metrics.tmp")
            with temporary.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(path)
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(record)


def training_geometry_config(config, stage):
    """Offline obstacle-width curriculum; complete-task geometry stays exact."""
    scale = float(stage.get("obstacle_scale_xy", 1.))
    height_scale = float(stage.get("obstacle_scale_z", 1.))
    if not np.isfinite(scale) or not 0 <= scale <= 1:
        raise ValueError("Offline obstacle scale must lie in [0, 1]")
    if not np.isfinite(height_scale) or not 0 < height_scale <= 1:
        raise ValueError("Offline obstacle height scale must lie in (0, 1]")
    if stage is config["tgpo"]["curriculum"]["stages"][-1] and (scale != 1 or height_scale != 1):
        raise ValueError("The complete task must use the final obstacle geometry")
    if scale == 1 and height_scale == 1:
        return config
    result = dict(config)
    result["obstacles"] = []
    if scale == 0:
        return result
    for obstacle in config["obstacles"]:
        item = dict(obstacle)
        x, y, z = obstacle["half_size"]
        item["half_size"] = [x * scale, y * scale, z * height_scale]
        item["center"] = list(obstacle["center"])
        item["center"][2] -= z * (1 - height_scale)
        result["obstacles"].append(item)
    return result


def pose_distance_scale(config):
    """Pose distance weight in metres per radian."""
    scale = float(config["tgpo"]["reward"].get("pose_distance_m_per_rad", 0.))
    if not np.isfinite(scale) or scale < 0:
        raise ValueError("Offline pose-distance scale must be finite and nonnegative")
    return scale


def history_score_feature_scales(config, count):
    """Positive input conditioning only; never scale STL/reward/acceptance."""
    values = config["tgpo"].get("history_score_feature_scales")
    if values is None:
        return None
    values = np.asarray(values, dtype=np.float32)
    if values.shape != (count,) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("One finite positive network-input scale is required per STL clause")
    return jnp.asarray(values)


def release_guidance_xy_fade(config):
    """Offline opening-distance activation inside the original placement region."""
    tolerance = float(config["manipulation"]["placement_xy_tolerance_m"])
    value = config["tgpo"]["reward"].get("release_guidance_xy_fade_m", .75 * tolerance)
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value) or not 0 < value <= tolerance):
        raise ValueError("Release-distance XY fade must be a finite positive length inside the unchanged placement tolerance")
    return float(value)


def release_guidance_height_band(config):
    """Height interval used by the placement distance reward."""
    reward = config["tgpo"]["reward"]
    full = float(reward.get("release_guidance_full_height_m", 0.))
    fade = float(reward.get("release_guidance_fade_m", .015))
    if (not np.isfinite(full) or not 0 <= full <= .05
            or not np.isfinite(fade) or not 0 < fade <= .05):
        raise ValueError("Release-distance guidance requires valid height/fade lengths")
    return full, fade


def offline_placement_time_domain(config, original):
    """Legal four-event training curriculum; full/online sampling is intact."""
    bounds = config["tgpo"]["curriculum"].get("placement_training_time_bounds_seconds")
    if bounds is None:
        return None
    bounds = np.asarray(bounds, dtype=float)
    dt = float(config["control_dt"])
    if (bounds.shape != (4, 2) or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] > bounds[:, 1])
            or not np.allclose(bounds / dt, np.rint(bounds / dt), atol=1e-7, rtol=0)):
        raise ValueError("Four finite, grid-aligned offline time bounds are required")
    result = np.asarray(original).copy()
    grid = np.rint(bounds / dt).astype(np.int32)
    if len(result) < 4 or np.any(grid[:, 0] < result[:4, 0]) or np.any(grid[:, 1] > result[:4, 1]):
        raise ValueError("Offline time sampling must remain inside original STL bounds")
    if np.any(np.maximum.accumulate(grid[:, 0]) > grid[:, 1]):
        raise ValueError("Offline time bounds admit no ordered allocation")
    result[:4] = grid
    return jnp.asarray(result)


def placement_distance(config, observation, transport=False, transport_target=None):
    """Offline placement shaping, continuous at approach and jaw contact.

    Remaining opening distance is bounded and nonnegative. Approaching D
    never increases it; commanded opening receives a gradient even while
    the real fingers are obstructed by the block. No command is overridden.
    """
    o = observation
    target = (np.asarray(transport_target) if transport and transport_target is not None else
              np.asarray(config["target_centers"][config["target_names"].index(config["manipulation"]["place"])]))
    obj = np.asarray(o["object_position"])
    distance = np.linalg.norm(obj - target)
    if transport:
        return distance + (0. if o["held"] else np.linalg.norm(o["tcp"] - obj))
    half = np.asarray(config["manipulation"]["object"]["size"]) / 2
    tabletop = config["table"]["center"][2] + config["table"]["half_size"][2]
    bottom = obj[2] - np.abs(o["object_rotation"][2]) @ half - tabletop
    tolerance = config["manipulation"]["placement_xy_tolerance_m"]
    near_xy = np.clip((tolerance - np.linalg.norm(obj[:2] - target[:2])) / release_guidance_xy_fade(config), 0., 1.)
    full_height, fade = release_guidance_height_band(config)
    near_table = np.clip((full_height + fade - bottom) / fade, 0., 1.)
    return distance + 10. * (.04 - o["opening_reference"] * near_xy * near_table)


def placement_opening_distance(config, observation, curriculum):
    """Current aperture-goal Rdist; default native placement stays identical."""
    field = "placement_opening_reference_min_m"
    if field not in curriculum:
        return placement_distance(config, observation,
                                  transport="placement_transport_radius_m" in curriculum,
                                  transport_target=placement_transport_target(config, curriculum))
    minimum = float(curriculum[field])
    maximum = float(curriculum.get("placement_opening_bottom_max_m", .015))
    if (not np.isfinite(minimum) or not 0 < minimum <= .03
            or not np.isfinite(maximum) or not 0 < maximum <= .03):
        raise ValueError("Auxiliary opening distance requires valid aperture/height goals")
    o = observation
    target = np.asarray(config["target_centers"][config["target_names"].index(config["manipulation"]["place"])])
    obj = np.asarray(o["object_position"])
    half = np.asarray(config["manipulation"]["object"]["size"]) / 2
    tabletop = config["table"]["center"][2] + config["table"]["half_size"][2]
    bottom = obj[2] - np.abs(o["object_rotation"][2]) @ half - tabletop
    tolerance = config["manipulation"]["placement_xy_tolerance_m"]
    near_xy = np.clip((tolerance - np.linalg.norm(obj[:2] - target[:2])) / release_guidance_xy_fade(config), 0., 1.)
    near_height = np.clip((maximum + .015 - bottom) / .015, 0., 1.)
    remaining = max(0., minimum - o["opening_reference"] * near_xy * near_height)
    return np.linalg.norm(obj - target) + 10. * remaining


def placement_transport_radius(config, stage):
    """Only offline transport lessons may defer the later stability clause."""
    if "placement_transport_radius_m" not in stage:
        if "placement_transport_center_height_m" in stage:
            raise ValueError("An offline hover height requires a held-transport lesson")
        return None
    radius = stage["placement_transport_radius_m"]
    deadline = next(c["interval"][1] for c in config["task_spec"]["clauses"]
                    if c["op"] == "F" and c.get("predicate") == "placed_" + config["manipulation"]["place"])
    if (not np.isfinite(radius) or not config["target_radius"] <= radius <= .5
            or stage["active_events"] != 4 or stage["horizon_seconds"] != deadline
            or not isinstance(stage.get("require_placement_support", False), bool)):
        raise ValueError("D transport is an offline four-event lesson ending at the placement deadline only")
    return radius


def placement_transport_target(config, stage):
    """Offline hover-then-descent goal; never an execution target override.

    Only the transport proxy and its existing distance reward use this
    optional height. Original target features, native placement predicates,
    final formula and all control actions remain governed by the task.
    """
    target = np.asarray(config["target_centers"][config["target_names"].index(config["manipulation"]["place"])]).copy()
    if "placement_transport_center_height_m" in stage:
        if placement_transport_radius(config, stage) is None:
            raise ValueError("Hover height requires an offline transport proxy")
        height = float(stage["placement_transport_center_height_m"])
        if not np.isfinite(height) or not target[2] <= height <= target[2] + .3:
            raise ValueError("Offline hover height must lie between the final centre and30cm above it")
        target[2] = height
    return target


class ManipulationActor(nn.Module):
    hidden: tuple = (512, 512, 512)
    initial_log_std: object = -1.5

    @nn.compact
    def __call__(self, x):
        for width in self.hidden:
            x = nn.tanh(nn.Dense(width, kernel_init=nn.initializers.orthogonal(np.sqrt(2)))(x))
        mean = nn.Dense(8, kernel_init=nn.initializers.orthogonal(.01))(x)
        log_std = self.param("log_std", nn.initializers.constant(jnp.asarray(self.initial_log_std)), (8,))
        return mean, jnp.clip(log_std, -5., 1.)


class NativeBatch:
    """Threaded native mj_step/mj_forward with feedback at each physical substep.

    Training and serial execution use the same continuous grasp evidence and
    substep safety minima. Quantitative envelopes remain evaluated on the
    control-step STL grid. This class contains no model prediction or payload weld.
    """

    def __init__(self, config, batch, threads=8, model=None):
        self.config = config
        first = ManipulationScene(config, model)
        self.envs = [first] + [ManipulationScene(config, first.model) for _ in range(batch - 1)]
        self.model = first.model
        self.threads = min(threads, batch)
        self.size = mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.control = np.empty((batch, first.substeps, self.model.nu))
        self.blend = np.arange(1, first.substeps + 1) / first.substeps
        self.feedback = NativeFeedback(self.model, [e.data for e in self.envs], self.threads,
            self.model.site('tcp').id, first.payload_body, first.payload_geom, first.table_geom,
            first.finger_by_geom, first.moving_geoms, config['collision_margin'],
            finger_table_margin=finger_table_margin(config))
        self._cache_tool_points()

    def reset(self, rng, evaluation=False):
        cfg = self.config['evaluation'] if evaluation else self.config['tgpo']
        jitter = cfg['initial_jitter_rad']
        obj_jitter = cfg['initial_object_xy_jitter_m']
        return [e.reset(np.asarray(self.config['home']) + rng.uniform(-jitter, jitter, 7),
                        rng.uniform(-obj_jitter, obj_jitter, 2)) for e in self.envs]

    def _cache_tool_points(self):
        """Preserve every planar tool extremum with each rigid body's hull."""
        probe = mujoco.MjData(self.model)
        probe.qpos[:] = self.envs[0].data.qpos
        probe.qpos[7:9] = 0.0
        mujoco.mj_kinematics(self.model, probe)
        tcp = probe.site('tcp').xpos
        rotation = probe.site('tcp').xmat.reshape(3, 3)
        bases = []
        directions = []
        groups = []
        for gid, vertices in self.envs[0].tool_vertices:
            world = vertices @ probe.geom_xmat[gid].reshape(3, 3).T + probe.geom_xpos[gid]
            bases.append((world - tcp) @ rotation)
            per_vertex = np.zeros((len(vertices), 2, 3))
            finger = self.envs[0].finger_by_geom[gid]
            groups.append(np.full(len(vertices), finger))
            if finger >= 0:
                body = self.model.geom_bodyid[gid]
                axis = rotation.T @ probe.xmat[body].reshape(3, 3) @ self.model.jnt_axis[7 + finger]
                per_vertex[:, finger, :] = axis
            directions.append(per_vertex)
        points, directions, groups = (np.concatenate(bases), np.concatenate(directions),
                                      np.concatenate(groups))
        # Hand and each finger translate rigidly in this frame. A linear
        # halfspace reaches its extreme on the convex hull of each group.
        selected = []
        for group in np.unique(groups):
            indices = np.flatnonzero(groups == group)
            selected.extend(indices[ConvexHull(points[indices]).vertices])
        selected = np.asarray(selected)
        self.tool_base = points[selected]
        self.tool_directions = directions[selected]

    def step(self, actions, evaluate_geometry=True):
        cfg = self.config
        first = self.envs[0]
        actions = np.asarray(actions)
        reference = np.asarray([e.reference for e in self.envs])
        opening = np.asarray([e.opening_reference for e in self.envs])
        previous_velocity = np.asarray([e.last_velocity for e in self.envs])
        q = np.asarray([e.data.qpos[:7] for e in self.envs])
        joint = np.clip(actions[:, :7], -cfg['joint_speed_limit'], cfg['joint_speed_limit'])
        bound = cfg['joint_acceleration_limit'] * first.dt
        joint = np.clip(joint, previous_velocity[:, :7] - bound, previous_velocity[:, :7] + bound)
        finger = finger_reference_velocity(cfg, actions[:, 7], opening)
        error = cfg['reference_error_limit']
        goals = np.clip(np.clip(reference + first.dt * joint, q - error, q + error),
                        first.limits[:, 0] + 0.01, first.limits[:, 1] - 0.01)
        opening_typed = opening.astype(finger.dtype)
        openings = np.clip(opening_typed + first.dt * finger, 0.0, 0.04)
        self.control[:, :, :7] = reference[:, None, :] + self.blend[None, :, None] * (goals - reference)[:, None, :]
        self.control[:, :, 7] = 255 * (opening[:, None] + self.blend[None, :] * (openings - opening_typed)[:, None]) / 0.04
        velocities = np.concatenate((joint, finger[:, None]), axis=-1)
        path = self.feedback.advance(self.control)
        final = path[:, -1]
        relative, relative_speed, evidence, age, held = self._substep_grasp(path)
        safety = self._substep_safety(path)
        observations = []
        for i, e in enumerate(self.envs):
            e.reference, e.opening_reference = (goals[i], float(openings[i]))
            e.last_velocity = velocities[i]
            e.finger_forces, e.support = (final[i, -4:-2].copy(), bool(final[i, -2] > 0.5))
            e.previous_relative, e.relative_speed = (relative[i], float(relative_speed[i]))
            e.grasp_evidence, e.grasp_age, e.held = (bool(evidence[i]), float(age[i]), bool(held[i]))
            e.forbidden = e._contacts()[2] if final[i, -1] < -1e-08 else []
            minimum_contact = float(path[i, :, -1].min())
            if minimum_contact < -1e-08 and (not e.forbidden):
                e.forbidden = [{'scope': 'training_native_substeps', 'minimum_clearance_m': minimum_contact}]
            e.instant_safety = float(safety[i, -1])
            e.minimum_safety = float(safety[i].min())
            e.task_step += 1
            observations.append(e.observe(evaluate_geometry=evaluate_geometry))
        return observations

    def _substep_grasp(self, path):
        """Accumulate the serial plant's unchanged grasp test every 2 ms."""
        offset = self.model.nq + self.model.nv
        tcp = path[:, :, offset:offset + 3]
        rotation = path[:, :, offset + 3:offset + 12].reshape(path.shape[:2] + (3, 3))
        payload = path[:, :, offset + 12:offset + 15]
        relatives = np.einsum('...ji,...j->...i', rotation, payload - tcp)
        previous = np.asarray([relatives[i, 0] if e.previous_relative is None else e.previous_relative
                               for i, e in enumerate(self.envs)])
        missing = np.asarray([e.previous_relative is None for e in self.envs])
        age = np.asarray([e.grasp_age for e in self.envs])
        for k in range(path.shape[1]):
            relative = relatives[:, k]
            speed = np.linalg.norm(relative - previous, axis=-1) / self.config['physics_dt']
            if k == 0:
                speed[missing] = 0.0
            evidence = (np.all(path[:, k, -4:-2] > 0.02, axis=-1)
                        & (np.linalg.norm(relative, axis=-1) < 0.04) & (speed < 0.05))
            age = np.where(evidence, age + self.config['physics_dt'], 0.0)
            previous = relative
        held = evidence & (age >= 0.05 - 1e-09)
        return (relative, speed, evidence, age, held)

    def _substep_safety(self, path):
        """Retain native contact, workspace and tool-edge minima between samples."""
        cfg = self.config
        offset = self.model.nq + self.model.nv
        tcp = path[:, :, offset:offset + 3]
        rotation = path[:, :, offset + 3:offset + 12].reshape(path.shape[:2] + (3, 3))
        payload = path[:, :, offset + 12:offset + 15]
        object_rotation = path[:, :, offset + 15:offset + 24].reshape(path.shape[:2] + (3, 3))
        qpos = path[:, :, :self.model.nq]
        first = self.envs[0]
        workspace, area = (cfg['workspace'], cfg['operating_area'])
        lo, hi = cfg['task']['tcp_height']
        extent = np.abs(object_rotation) @ (np.asarray(cfg['manipulation']['object']['size']) / 2)
        safety = np.minimum.reduce((path[:, :, -1], tcp[:, :, 2] - lo, hi - tcp[:, :, 2],
            np.min(tcp[:, :, :2] - workspace['xy_min'], axis=-1),
            np.min(np.asarray(workspace['xy_max']) - tcp[:, :, :2], axis=-1),
            np.min(payload[:, :, :2] - extent[:, :, :2] - area['xy_min'], axis=-1),
            np.min(np.asarray(area['xy_max']) - payload[:, :, :2] - extent[:, :, :2], axis=-1),
            np.min(qpos[:, :, :7] - first.limits[:, 0], axis=-1),
            np.min(first.limits[:, 1] - qpos[:, :, :7], axis=-1)))
        overtravel = np.maximum.reduce((np.zeros(path.shape[:2]), -qpos[:, :, 7:9].min(-1), qpos[:, :, 7:9].max(-1) - 0.04))
        edge = np.minimum(np.min(tcp[:, :, :2] - area['xy_min'], axis=-1), np.min(np.asarray(area['xy_max']) - tcp[:, :, :2], axis=-1))
        bound = edge - first.tool_radius_m - overtravel - area['tool_edge_margin']
        worlds, ticks = np.nonzero(bound < safety)
        if len(worlds):
            exact = self.feedback.tool_plane_clearance(tcp[worlds, ticks], rotation[worlds, ticks],
                qpos[worlds, ticks, 7:9], self.tool_base, self.tool_directions, area)
            safety[worlds, ticks] = np.minimum(safety[worlds, ticks], exact)
        return safety

    def close(self):
        pass


def stack_observations(observations):
    names = ("q", "dq", "fingers", "reference", "opening_reference", "previous_action", "tcp", "tcp_rotation",
             "object_position", "object_rotation", "object_velocity", "held", "supported", "finger_forces")
    return {name: np.asarray([o[name] for o in observations], np.float32) for name in names}


class ManipulationTGPO:
    def __init__(self, config, model):
        self.config = config
        self.pose_distance_m_per_rad = pose_distance_scale(config)
        self.formula = BoundedFormula(config["task_spec"]["clauses"], config["control_dt"], config["task"]["horizon"], predicate_names(config))
        self.domain = jnp.asarray(self.formula.event_domain)
        self.witness_groups = []
        signatures = []
        for k, clause_index in enumerate(self.formula.event_indices):
            signature = (self.formula.ops[clause_index], tuple(self.formula.windows[clause_index]),
                         tuple(sorted(self.formula.right[clause_index])))
            if signatures and signature[0] == "U" and signature == signatures[-1]:
                self.witness_groups[-1].append(k)
            else:
                self.witness_groups.append([k])
            signatures.append(signature)
        self.independent_times = tuple(group[0] for group in self.witness_groups)
        self.witness_expansion = tuple(g for g, group in enumerate(self.witness_groups) for _ in group)
        self.has_shared_witness = len(self.witness_groups) != len(self.formula.event_indices)
        self.history_scales = history_score_feature_scales(config, len(self.formula.ops))
        self.offline_placement_domain = offline_placement_time_domain(config, self.formula.event_domain)
        self.offline_prefix_domains = {}
        for count, seconds in config["tgpo"]["curriculum"].get("training_time_bounds_seconds_by_active_events", {}).items():
            count = int(count)
            bounds = np.asarray(seconds, float)
            original = self.formula.event_domain
            if (not 0 < count < len(original) or bounds.shape != (count, 2)
                    or not np.isfinite(bounds).all() or np.any(bounds[:, 0] > bounds[:, 1])
                    or not np.allclose(bounds / self.formula.dt, np.rint(bounds / self.formula.dt), atol=1e-7, rtol=0)):
                raise ValueError("Offline prefix time bounds must be finite, ordered and grid aligned")
            grid = np.rint(bounds / self.formula.dt).astype(np.int32)
            if (np.any(grid[:, 0] < original[:count, 0]) or np.any(grid[:, 1] > original[:count, 1])
                    or np.any(np.maximum.accumulate(grid[:, 0]) > grid[:, 1])):
                raise ValueError("Offline prefix bounds must admit an ordered allocation inside the original task")
            domain = np.asarray(original).copy()
            domain[:count] = grid
            self.offline_prefix_domains[count] = jnp.asarray(domain)
        for stage in config["tgpo"]["curriculum"]["stages"]:
            self.independent_event_count(stage["active_events"])
        for domain in (self.domain, *self.offline_prefix_domains.values(),
                       *((self.offline_placement_domain,) if self.offline_placement_domain is not None else ())):
            for group in self.witness_groups:
                bounds = np.asarray(domain)[group]
                if bounds[:, 0].max() > bounds[:, 1].min():
                    raise ValueError("Shared Until witnesses require overlapping offline time bounds")
        release_guidance_height_band(config)
        bounds = np.asarray(self.formula.event_domain)
        if np.any(np.maximum.accumulate(bounds[:, 0]) > bounds[:, 1]):
            raise ValueError("Sequential subgoals have no ordered time assignment")
        exploration = config["tgpo"]["initial_log_std"]
        if isinstance(exploration, list):
            if len(exploration) != 8:
                raise ValueError("Diagonal Gaussian exploration needs one scale per actuator")
            exploration = tuple(exploration)
        self.actor = ManipulationActor(tuple(config["tgpo"]["hidden"]), exploration)
        self.critic = Critic(tuple(config["tgpo"]["hidden"]))
        self.limits = jnp.asarray(model.jnt_range[:7], jnp.float32)
        self.targets = jnp.asarray([config["target_centers"][config["target_names"].index(n)] for n in target_roles(config)], jnp.float32)
        self.speed = jnp.asarray([config["joint_speed_limit"]] * 7 + [.04], jnp.float32)
        self.features = jax.jit(self._features)
        self.advance = jax.jit(self.formula.advance, static_argnames=("tolerance",))
        self.act = jax.jit(self._act)
        self.sample_times = jax.jit(self._sample_times, static_argnames=("active_events",))
        self.select_times = jax.jit(self._select_times, static_argnames=("active_events",))

    def _features(self, o, h, times):
        bounded = lambda x: jnp.nan_to_num(jnp.clip(x, -10, 10), nan=-10) / 10
        flat = lambda x: jnp.reshape(x, x.shape[:-2] + (-1,))
        lo, hi = self.limits[:, 0], self.limits[:, 1]
        scores = h.scores if self.history_scales is None else h.scores * self.history_scales
        return jnp.concatenate((2 * (o["q"] - lo) / (hi - lo) - 1,
            o["dq"] / self.config["joint_speed_limit"],
            (o["reference"] - o["q"]) / self.config["reference_error_limit"],
            o["previous_action"] / self.speed, o["fingers"] / .04, o["opening_reference"][..., None] / .04,
            o["tcp"], flat(o["tcp_rotation"]), o["object_position"], flat(o["object_rotation"]),
            o["object_velocity"] / .2, (o["object_position"] - o["tcp"]) / .1,
            o["held"][..., None], o["supported"][..., None], jnp.clip(o["finger_forces"], 0, 5) / 5,
            flat(self.targets - o["tcp"][..., None, :]), times / self.formula.horizon,
            h.step[..., None] / self.formula.horizon, bounded(scores), bounded(h.prefix), h.grounded.astype(jnp.float32)), -1)

    def _act(self, actor, critic, o, history, times, key, deterministic=False):
        features = self._features(o, history, times)
        mean, log_std = self.actor.apply(actor, features)
        latent = mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape) * (1 - deterministic)
        return self.speed * jnp.tanh(latent), {"features": features, "latent": latent,
            "old_log_prob": gaussian_log_prob(mean, log_std, latent), "value": self.critic.apply(critic, features)}

    def sampling_domain(self, active_events=None):
        domain = (self.offline_placement_domain
                  if active_events == 4 and self.offline_placement_domain is not None else self.domain)
        domain = self.offline_prefix_domains.get(active_events, domain)
        if active_events is None:
            return domain
        midpoint = jnp.rint(domain.mean(-1)).astype(jnp.int32)
        return jnp.where((jnp.arange(len(midpoint)) < active_events)[:,None],domain,midpoint[:,None])

    def uniform(self, key, count, domain=None, active_events=None):
        domain = self.domain if domain is None else domain
        result = ordered_discrete_uniform(key, count, self.independent_domain(domain),
                                          self.independent_event_count(active_events))
        return self.expand_witness_times(result)

    def independent_event_count(self, active_events=None):
        if active_events is None:
            return len(self.witness_groups)
        for group in self.witness_groups:
            if group[0] < active_events <= group[-1]:
                raise ValueError("A prefix cannot split one shared Until witness")
        return sum(group[-1] < active_events for group in self.witness_groups)

    def independent_domain(self, domain):
        if not self.has_shared_witness:
            return domain
        return jnp.stack([jnp.stack((jnp.max(domain[jnp.asarray(group), 0]),
                                    jnp.min(domain[jnp.asarray(group), 1])))
                          for group in self.witness_groups])

    def expand_witness_times(self, times):
        return times if not self.has_shared_witness else times[..., jnp.asarray(self.witness_expansion)]

    def _sample_times(self, key, critic, o, history, elite_times, elite_scores, active_events=None):
        cfg = self.config["tgpo"]["sampling"]
        full_domain = self.sampling_domain(active_events)
        domain = self.independent_domain(full_domain)
        dimensions = self.independent_event_count(active_events)
        draw = lambda seed, n: ordered_discrete_uniform(seed, n, domain, dimensions)
        batch = o["q"].shape[0]
        nu, nm = int(batch * cfg["uniform_fraction"]), int(batch * cfg["mcmc_fraction"])
        ne = batch - nu - nm
        ku, km, ke, kf = jax.random.split(key, 4)
        uniform = draw(ku, nu)
        if nm:
            ob = jax.tree.map(lambda a: a[nu:nu + nm], o)
            hist = jax.tree.map(lambda a: a[nu:nu + nm], history)
            score = lambda t: self.critic.apply(critic, self._features(ob, hist, self.expand_witness_times(t)))
            km, ki = jax.random.split(km)
            chain, acceptance = discrete_metropolis_hastings(km, draw(ki, nm), domain,
                score, cfg["steps"], cfg["warmup"], cfg["proposal_steps"], cfg["temperature"],
                hold_fixed_coordinates=dimensions < len(self.witness_groups),
                select_best=True, ordered_dimensions=dimensions)
        else:
            chain, acceptance = jnp.zeros((0, len(self.witness_groups)), jnp.int32), jnp.array(0.)
        full_pool = jnp.clip(elite_times, full_domain[:, 0], full_domain[:, 1])
        pool = jnp.clip(full_pool[..., jnp.asarray(self.independent_times)], domain[:, 0], domain[:, 1])
        consistent = jnp.all(full_pool == self.expand_witness_times(pool), axis=-1)
        eligible = jnp.isfinite(elite_scores) & ordered_time_mask(pool, dimensions) & consistent
        count = jnp.sum(eligible)
        packed = jnp.argsort(~eligible, stable=True)
        indices = packed[jax.random.randint(ke, (ne,), 0, jnp.maximum(1, count))]
        elite = jnp.where(count > 0, pool[indices], draw(kf, ne))
        return self.expand_witness_times(jnp.clip(jnp.concatenate((uniform, chain, elite)),domain[:,0],domain[:,1])), acceptance

    def _select_times(self, keys, critic, observations, history, elite_times, elite_scores, active_events=None):
        """The deployed critic argmax, independently for each initial state."""
        def select(key, observed, hist):
            obs = jax.tree.map(lambda a: jnp.broadcast_to(a, (64,) + a.shape), observed)
            histories = jax.tree.map(lambda a: jnp.broadcast_to(a, (64,) + a.shape), hist)
            candidates, acceptance = self._sample_times(key, critic, obs, histories, elite_times, elite_scores, active_events)
            values = self.critic.apply(critic, self._features(obs, histories, candidates))
            return candidates[jnp.argmax(values)], acceptance
        times, acceptance = jax.vmap(select)(keys, observations, history)
        return times, jnp.mean(acceptance)

    def reward_distance(self, observations, history, active_events, curriculum=None):
        """Task-specific Rdist, physical metres; controls remain unconstrained.

        Grasp distance includes approach/alignment and aperture error. After
        actual contact establishes held, the pickup subgoal is lift clearance.
        Carry/place distance may also measure payload tilt from upright. Yaw
        is free, as in the original placed_D predicate. This is an offline
        task metric, not an extra STL clause, IK target or control override.
        """
        cfg, m = self.config, self.config["manipulation"]
        centers = dict(zip(cfg["target_names"], np.asarray(cfg["target_centers"])))
        distances = []
        flags = np.asarray(history.grounded)
        lift_bottom = (curriculum or {}).get("lift_bottom_min_m", m["lift_object_bottom_min_m"])
        index = np.minimum(np.sum(np.cumprod(flags[:, :active_events].astype(int), axis=-1), axis=-1), active_events - 1)
        for i, o in enumerate(observations):
            event = int(index[i]); p, tcp = o["object_position"], o["tcp"]
            if event == 0:
                mode = (curriculum or {}).get("pickup_mode", "lift")
                if mode == "approach":
                    distance = (np.linalg.norm(tcp - p) + .3 * max(0., o["tcp_rotation"][2, 2] + 1.)
                                + .5 * abs(o["opening_reference"] - .04))
                elif o["held"]:
                    distance = max(0., lift_bottom + .025 + .02 - p[2])
                else:
                    delta = tcp - p
                    # A continuous aperture target avoids rewarding a hover
                    # immediately outside a discontinuous open/close boundary.
                    aperture = .04 * np.clip((np.linalg.norm(delta) - .012) / .035, 0., 1.)
                    alignment = .3 * max(0., o["tcp_rotation"][2, 2] + 1.)
                    remaining_lift = max(0., lift_bottom + .025 + .02 - p[2])
                    # Increase closure guidance together with approach guidance:
                    # 3 - 2*.04/.035 > 0, so an open gripper cannot earn a
                    # better distance reward by hovering outside the object.
                    distance = 3. * np.linalg.norm(delta) + remaining_lift + 2. * abs(o["opening_reference"] - aperture) + alignment
            elif event in (1, 2):
                distance = np.linalg.norm(p - centers[target_roles(self.config)[event]])
                if not o["held"]:
                    distance += np.linalg.norm(tcp - p)
            elif event == 3:
                distance = placement_opening_distance(cfg, o, curriculum or {})
            else:
                distance = np.linalg.norm(tcp - centers["E"])
            if self.pose_distance_m_per_rad > 0 and event in (1, 2, 3):
                tilt = np.arccos(np.clip(o["object_rotation"][2, 2], -1., 1.))
                distance += self.pose_distance_m_per_rad * tilt
            distances.append(-distance)
        # Eq. (12) activates Rdist until the last subgoal's upper time bound;
        # obtaining an earlier certificate does not deactivate it. Continue
        # encouraging the last goal's centre rather than only its boundary.
        last_clause = self.formula.event_indices[active_events - 1]
        deadline = self.formula.windows[last_clause, 1]
        active = np.asarray(history.step) < deadline
        return np.asarray(distances, np.float32) * active


def apply_carry_pose_curriculum(config, stage, values, obs):
    """Apply carry pose curriculum."""
    if "carry_upright_angle_deg" not in stage:
        return values
    angle = float(stage["carry_upright_angle_deg"])
    events = [clause for clause in config["task_spec"]["clauses"] if clause["op"] != "G"]
    if (not np.isfinite(angle) or not 0 < angle < 180
            or stage["active_events"] != 3
            or stage["horizon_seconds"] != events[2]["interval"][1]):
        raise ValueError("Upright lessons require a three-event carry prefix and valid tilt bound")
    cosine = np.cos(np.deg2rad(angle))
    upright = (np.asarray(obs["object_rotation"])[..., 2, 2] - cosine) / (1 - cosine)
    column = predicate_names(config).index(target_roles(config)[2])
    result = values.copy()
    result[:, column] = np.minimum(result[:, column], upright)
    return result


def apply_placement_height_curriculum(config, stage, values, obs):
    """Offline touchdown proxy only; native support/release stay unchanged."""
    if "placement_bottom_max_m" not in stage:
        return values
    maximum = float(stage["placement_bottom_max_m"])
    deadline = next(c["interval"][1] for c in config["task_spec"]["clauses"]
                    if c["op"] == "F" and c.get("predicate") == "placed_" + config["manipulation"]["place"])
    if (not np.isfinite(maximum) or not 0 < maximum <= .05
            or stage.get("active_events") != 4 or stage.get("horizon_seconds") != deadline
            or "placement_transport_radius_m" not in stage
            or stage.get("require_placement_support", False)):
        raise ValueError("Height lessons require a finite positive ceiling and a held-near-D prefix without a native-support override")
    half = np.asarray(config["manipulation"]["object"]["size"]) / 2
    tabletop = config["table"]["center"][2] + config["table"]["half_size"][2]
    bottom = obs["object_position"][..., 2] - np.abs(obs["object_rotation"][..., 2, :]) @ half - tabletop
    column = 8
    values[:, column] = np.minimum(values[:, column], (maximum - bottom) / config["task"]["distance_scale"])
    return values


def apply_placement_release_curriculum(config, stage, values, observations):
    """Offline native-release lessons; original placement remains unchanged."""
    field = "placement_release_upright_angle_deg"
    if "placement_release_curriculum" not in stage:
        if field in stage:
            raise ValueError("A release-angle lesson requires the native-release curriculum flag")
        return values
    if (stage["placement_release_curriculum"] is not True
            or stage.get("active_events") != 4 or stage.get("horizon_seconds") != 48.
            or "placement_transport_radius_m" in stage or "placement_bottom_max_m" in stage):
        raise ValueError("Release lessons require the original four-event placement prefix without held-transport proxies")
    angle = stage.get(field)
    if angle is not None and (not np.isfinite(angle) or not 10. <= angle <= 90.):
        raise ValueError("Offline release-angle conditioning must retain the original10deg endpoint")
    m = config["manipulation"]
    def array(name):
        return np.asarray([o[name] for o in observations])
    def norm(v):
        return np.sqrt(np.vecdot(v, v))
    obj = array("object_position")
    target = np.asarray(config["target_centers"][config["target_names"].index(config["manipulation"]["place"])])
    held = np.where(array("held"), 1., -1.)
    opened = (np.min(array("fingers"), axis=-1) - .032) / .008
    released = np.minimum(np.minimum(opened, -held), np.where(np.any(array("finger_forces") > .02, axis=-1), -1., 1.))
    terms = [(m["placement_xy_tolerance_m"] - norm(obj[:, :2] - target[:2])) / config["task"]["distance_scale"]]
    if angle is not None:
        terms.append((m["placement_center_height_tolerance_m"] - np.abs(obj[:, 2] - target[2])) / .005)
    terms.append((m["placement_speed_tolerance_m_s"] - norm(array("object_velocity"))) / .01)
    if angle is not None:
        cosine = np.cos(np.deg2rad(angle))
        terms.append((array("object_rotation")[:, 2, 2] - cosine) / (1 - cosine))
    terms.extend((np.where(array("supported"), 1., -1.), released))
    placed = np.minimum.reduce(terms)
    for column in (8, 9):
        values[:, column] = placed
    return values


def apply_placement_transport_pose_curriculum(config, stage, values, observations):
    """Offline held-near-D orientation lesson; never a native placed certificate."""
    if "placement_transport_upright_angle_deg" not in stage:
        return values
    radius = placement_transport_radius(config, stage)
    angle = float(stage["placement_transport_upright_angle_deg"])
    forbidden = ("carry_upright_angle_deg", "placement_release_curriculum")
    if (radius is None or not np.isfinite(angle) or not 10. <= angle <= 90.
            or any(name in stage for name in forbidden)):
        raise ValueError("D pose lessons require an unmixed held-near-D prefix and an upright bound in [10,90] degrees")
    if "placement_bottom_max_m" in stage:
        maximum = float(stage["placement_bottom_max_m"])
        if not np.isfinite(maximum) or not 0 < maximum <= .05 or stage.get("require_placement_support", False):
            raise ValueError("Combined offline height/pose lessons require a valid positive height proxy without native support")
    cosine = np.cos(np.deg2rad(angle))
    upright = (np.asarray([o["object_rotation"][2, 2] for o in observations]) - cosine) / (1 - cosine)
    result = values.copy()
    column = 8
    result[:, column] = np.minimum(result[:, column], upright)
    return result


def apply_placement_opening_curriculum(config, stage, values, obs):
    """Offline aperture-state proxy only; never native released placement."""
    field = "placement_opening_reference_min_m"
    ceiling_field = "placement_opening_bottom_max_m"
    angle_field = "placement_opening_upright_angle_deg"
    prefix_field = "placement_opening_hold_prefix"
    hold_prefix = stage.get(prefix_field, False)
    if not isinstance(hold_prefix, bool):
        raise ValueError("A stability-prefix marker must be a boolean")
    if field not in stage:
        if ceiling_field in stage or angle_field in stage or hold_prefix:
            raise ValueError("Opening height/pose constraints require an aperture curriculum")
        return values
    angle = stage.get(angle_field)
    minimum = float(stage[field])
    maximum = float(stage.get(ceiling_field, .015))
    deadline = next(c["interval"][1] for c in config["task_spec"]["clauses"]
                    if c["op"] == "F" and c.get("predicate") == "placed_" + config["manipulation"]["place"])
    # An optional longer lesson uses the task's EXISTING complete stability
    # window. The original F deadline and all original formula windows stay
    # unchanged; only the explicitly marked offline proxy is observed longer.
    hold_ends = [c["interval"][1] for c in config["task_spec"]["clauses"]
                 if c["op"] == "G"
                 and c.get("predicate") == "stable_" + config["manipulation"]["place"]
                 and c["interval"][0] == deadline]
    allowed_horizons = (deadline, *hold_ends)
    horizon = stage.get("horizon_seconds")
    valid_horizon = horizon in allowed_horizons
    if hold_prefix:
        # Explicit OFFLINE partial-G lesson; never a full-window certificate.
        valid_horizon = (len(hold_ends) == 1
                         and isinstance(horizon, (int, float)) and not isinstance(horizon, bool)
                         and np.isfinite(horizon) and deadline <= horizon <= hold_ends[0]
                         and np.isclose(horizon / config["control_dt"],
                                        round(horizon / config["control_dt"]), rtol=0, atol=1e-7))
    forbidden = ("placement_transport_radius_m", "placement_bottom_max_m",
                 "placement_transport_upright_angle_deg", "carry_upright_angle_deg",
                 "placement_release_curriculum", "placement_release_upright_angle_deg",
                 "require_placement_support", "target_radii_m")
    if (not np.isfinite(minimum) or not 0 < minimum <= .03
            or (angle is not None and (not np.isfinite(angle) or not 10. <= angle <= 90.))
            or not np.isfinite(maximum) or not 0 < maximum <= .03
            or stage.get("active_events") != 4 or not valid_horizon
            or stage.get("pickup_mode") != "lift" or any(k in stage for k in forbidden)):
        raise ValueError("Opening proxies require a four-event prefix ending at the placement deadline, original stability-window end, or a marked on-grid prefix within that window and valid aperture/height bounds without other placement proxies")
    target = np.asarray(config["target_centers"][config["target_names"].index(config["manipulation"]["place"])])
    position = np.asarray(obs["object_position"])
    half = np.asarray(config["manipulation"]["object"]["size"]) / 2
    tabletop = config["table"]["center"][2] + config["table"]["half_size"][2]
    bottom = position[:, 2] - np.abs(obs["object_rotation"][:, 2, :]) @ half - tabletop
    xy = (config["manipulation"]["placement_xy_tolerance_m"]
          - np.linalg.norm(position[:, :2] - target[:2], axis=-1)) / config["task"]["distance_scale"]
    height = (maximum - bottom) / config["task"]["distance_scale"]
    aperture = (np.asarray(obs["opening_reference"]) - minimum) / .04
    terms = [xy, height, aperture]
    if angle is not None:
        cosine = np.cos(np.deg2rad(float(angle)))
        upright = (np.asarray(obs["object_rotation"])[:, 2, 2] - cosine) / (1 - cosine)
        terms.append(upright)
    proxy = np.minimum.reduce(terms)
    result = values.copy()
    for column in (8, 9):
        result[:, column] = proxy
    return result


class ManipulationTrainer:
    def __init__(self, config, output, seed=1007, batch_size=None):
        self.config = config
        for stage in config["tgpo"]["curriculum"]["stages"]:
            training_geometry_config(config, stage)
            placement_transport_target(config, stage)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.batch_size = batch_size or config["tgpo"]["batch_size"]
        self.plant = NativeBatch(config, self.batch_size, threads=config["tgpo"].get("rollout_threads",8))
        self.planner = p = ManipulationTGPO(config, self.plant.model)
        from .manipulation_control import ManipulationPrediction
        # Evaluate the same envelopes in one GPU batch from measured states;
        # this invokes no prediction step and cannot move/attach the payload.
        self.measured_geometry = jax.jit(ManipulationPrediction(config).predicates)
        self.training_obstacle_scale_xy = 1.
        self.training_obstacle_scale_z = 1.
        self.rng = np.random.default_rng(seed)
        self.key = jax.random.PRNGKey(seed)
        obs = stack_observations([e.observe() for e in self.plant.envs])
        hist = p.formula.empty((self.batch_size,))
        times = p.uniform(self.key, self.batch_size)
        features = p.features(obs, hist, times)
        cfg = config["tgpo"]
        optimizer = lambda rate: optax.chain(optax.clip_by_global_norm(cfg["grad_norm_clip"]), optax.adam(rate))
        self.key, ka, kc = jax.random.split(self.key, 3)
        self.actor = TrainState.create(apply_fn=p.actor.apply, params=p.actor.init(ka, features),
                                      tx=optimizer(cfg.get("actor_learning_rate", cfg["learning_rate"])))
        self.critic = TrainState.create(apply_fn=p.critic.apply, params=p.critic.init(kc, features), tx=optimizer(cfg["learning_rate"]))
        self.elite_times = jnp.zeros((cfg["elite_size"], len(p.formula.event_indices)), jnp.int32)
        self.elite_scores = jnp.full((cfg["elite_size"],), -jnp.inf)
        self.stage, self.stage_iterations, self.iteration = 0, 0, 0
        self.best_native_success = 0.
        self.full_task_validation_rate = -1.
        self.closed_loop_retry_after_iteration = 0
        self.stage_validation_passes = 0
        self.validation_batch_rates = []
        self.last_deployed_validation = None
        self.critic_calibration = None
        self.entry_critic_warmup = 0
        self.last_update_kind = None
        self.optimizer_batching = None
        self.collection_diagnostics = {}
        self.sources = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for pattern in ("*.py", "*.c") for path in Path(__file__).parent.glob(pattern)}
        self.update = jax.jit(self._update)
        self.fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

    def _update(self, actor, critic, data):
        cfg = self.config["tgpo"]
        def actor_loss(params):
            mean, log_std = self.planner.actor.apply(params, data["features"])
            ratio = jnp.exp(gaussian_log_prob(mean, log_std, data["latent"]) - data["old_log_prob"])
            first = ratio * data["advantage"]
            second = jnp.clip(ratio, 1 - cfg["clip_epsilon"], 1 + cfg["clip_epsilon"]) * data["advantage"]
            entropy = jnp.sum(log_std + .5 * jnp.log(2 * jnp.pi * jnp.e))
            return -jnp.mean(jnp.minimum(first, second)) - cfg["entropy_coefficient"] * entropy
        def critic_loss(params):
            return .5 * jnp.mean((self.planner.critic.apply(params, data["features"]) - data["target"]) ** 2)
        a_loss, ag = jax.value_and_grad(actor_loss)(actor.params)
        c_loss, cg = jax.value_and_grad(critic_loss)(critic.params)
        return actor.apply_gradients(grads=ag), critic.apply_gradients(grads=cg), jnp.stack((a_loss, c_loss))

    def stage_spec(self):
        cfg = self.config["tgpo"]["curriculum"]
        return cfg["stages"][self.stage]

    @property
    def final_stage(self):
        return len(self.config["tgpo"]["curriculum"]["stages"]) - 1

    def queue_entry_critic_calibration(self):
        """Schedule existing value regression after a real lesson promotion.

        No actor update or admission evidence is granted by this schedule.
        Pending updates are saved normally and are never restarted on resume.
        """
        if self.entry_critic_warmup:
            if self.critic_calibration and self.critic_calibration["remaining_updates"]:
                raise RuntimeError("Cannot replace a pending critic calibration")
            self.critic_calibration = {
                "started_at_global_update": int(self.iteration),
                "total_updates": self.entry_critic_warmup,
                "remaining_updates": self.entry_critic_warmup,
                "actor_and_Adam_frozen": True,
                "target": "Measured discounted Monte Carlo return",
                "reason": "curriculum_entry",
                "curriculum_task": self.stage_spec()["name"],
            }

    def _active_scores(self, history, horizon):
        stage = self.stage_spec()
        events = set(self.planner.formula.event_indices[:stage["active_events"]])
        indices = [i for i, op in enumerate(self.planner.formula.ops)
                   if (self.planner.formula.windows[i, 0] <= horizon if op == "G"
                       else i in events and self.planner.formula.windows[i, 1] <= horizon)]
        if placement_transport_radius(self.config, stage) is not None:
            # Teach transport/touchdown before release. The original stable_D
            # clause returns in place_D and every complete-task evaluation.
            indices = [i for i in indices if not (self.planner.formula.ops[i] == "G"
                       and self.planner.formula.clauses[i].get("predicate") == "stable_" + self.config["manipulation"]["place"])]
        if stage.get("pickup_mode") == "approach":
            indices = [0, 1]  # explicit offline approach curriculum, not original-task success
        return history.scores[..., indices]

    def measured_values(self, observations, obs, *, geometry=True):
        values = native_batch_predicates(self.config, observations)
        if geometry:
            safety = np.asarray(self.measured_geometry(obs))[..., 0]
            values[:, 0] = np.minimum(values[:, 0], safety)
        stage = self.stage_spec()
        if stage.get("pickup_mode") == "approach":
            delta = obs["tcp"] - obs["object_position"]
            reach = (stage["approach_radius_m"] - np.linalg.norm(delta, axis=-1)) / self.config["task"]["distance_scale"]
            down = (-obs["tcp_rotation"][..., 2, 2] - np.cos(np.deg2rad(15))) / (1 - np.cos(np.deg2rad(15)))
            opened = (np.min(obs["fingers"], axis=-1) - .032) / .008
            values[:, 2] = np.minimum(np.minimum(reach, down), opened)
        elif stage.get("pickup_mode") == "grasp":
            values[:, 2] = values[:, 3]  # native bilateral sustained-contact evidence
        elif "lift_bottom_min_m" in stage:
            minimum = stage["lift_bottom_min_m"]
            if not 0 < minimum <= self.config["manipulation"]["lift_object_bottom_min_m"]:
                raise ValueError("Offline lift curriculum must end at the original physical requirement")
            half = np.asarray(self.config["manipulation"]["object"]["size"]) / 2
            bottom = obs["object_position"][..., 2] - np.abs(obs["object_rotation"][..., 2, :]) @ half
            values[:, 2] = np.minimum(values[:, 3], (bottom - minimum) / self.config["task"]["distance_scale"])
        # Offline goal-radius lessons preserve native held evidence, all
        # obstacles, Until guards, and the original final 4 cm acceptance.
        for name, radius in stage.get("target_radii_m", {}).items():
            if name not in ("B", "C", "E") or not self.config["target_radius"] <= radius <= .5:
                raise ValueError("Only enlarged offline B/C/E target regions are supported")
            target = self.config["target_names"].index(name)
            column = predicate_names(self.config).index("at_E" if name == "E" else name)
            position = obs["tcp"] if name == "E" else obs["object_position"]
            values[:, column] = (radius - np.linalg.norm(position - np.asarray(self.config["target_centers"][target]), axis=-1)) / self.config["task"]["distance_scale"]
        values = apply_carry_pose_curriculum(self.config, stage, values, obs)
        radius = placement_transport_radius(self.config, stage)
        if radius is not None:
            # These records explicitly describe a held-near-D curriculum,
            # never physical release or original-formula placement success.
            target = placement_transport_target(self.config, stage)
            near = (radius - np.linalg.norm(obs["object_position"] - target, axis=-1)) / self.config["task"]["distance_scale"]
            values[:, 8] = np.minimum(values[:, PREDICATES.index("held")], near)
            if stage.get("require_placement_support", False):
                values[:, 8] = np.minimum(values[:, 8],
                    np.where(obs["supported"], 1., -1.))
        values = apply_placement_height_curriculum(self.config, self.stage_spec(), values, obs)
        values = apply_placement_transport_pose_curriculum(self.config, stage, values, observations)
        values = apply_placement_release_curriculum(self.config, self.stage_spec(), values, observations)
        return apply_placement_opening_curriculum(self.config, stage, values, obs)

    def collect(self, deterministic=False, select_times=False):
        p, cfg = self.planner, self.config["tgpo"]
        stage = self.stage_spec()
        scale = float(stage.get("obstacle_scale_xy", 1.))
        height_scale = float(stage.get("obstacle_scale_z", 1.))
        if (scale, height_scale) != (self.training_obstacle_scale_xy, self.training_obstacle_scale_z):
            from .manipulation_control import ManipulationPrediction
            geometry = training_geometry_config(self.config, stage)
            replacement = NativeBatch(geometry, self.batch_size, threads=cfg.get("rollout_threads", 8))
            self.plant.close()
            self.plant = replacement
            self.measured_geometry = jax.jit(ManipulationPrediction(geometry).predicates)
            self.training_obstacle_scale_xy = scale
            self.training_obstacle_scale_z = height_scale
        seconds = stage["horizon_seconds"]
        horizon = round(seconds / self.config["control_dt"])
        active_events = stage["active_events"]
        success_start_step = placement_completion_start_step(self.config, stage)
        substeps = round(cfg["policy_dt"] / self.config["control_dt"])
        observations = self.plant.reset(self.rng)
        obs = stack_observations(observations)
        values = self.measured_values(observations, obs, geometry=False)
        hist = p.advance(p.formula.empty((self.batch_size,)), values)
        self.key, kt = jax.random.split(self.key)
        if select_times:
            times, acceptance = p.select_times(jax.random.split(kt, self.batch_size), self.critic.params,
                                               obs, hist, self.elite_times, self.elite_scores, active_events=active_events)
        else:
            times, acceptance = p.sample_times(kt, self.critic.params, obs, hist, self.elite_times, self.elite_scores,
                                               active_events=active_events)
        if not np.all(np.asarray(ordered_time_mask(times, active_events))):
            raise RuntimeError("Time allocation violates the active subgoal order")
        transitions = []
        minimum_tcp_z = np.full(self.batch_size, np.inf)
        maximum_object_z = np.full(self.batch_size, -np.inf)
        ever_held = np.zeros(self.batch_size, bool)
        for start in range(0, horizon, substeps):
            self.key, ka = jax.random.split(self.key)
            action, data = p.act(self.actor.params, self.critic.params, obs, hist, times, ka, deterministic)
            action = np.asarray(action)
            reward = np.zeros(self.batch_size, np.float32)
            before = grounded_progress(hist, active_events)
            for _ in range(min(substeps, horizon - start)):
                observations = self.plant.step(action, evaluate_geometry=False)
                minimum_tcp_z = np.minimum(minimum_tcp_z, [o["tcp"][2] for o in observations])
                maximum_object_z = np.maximum(maximum_object_z, [o["object_position"][2] for o in observations])
                ever_held |= np.asarray([o["held"] for o in observations])
                obs = stack_observations(observations)
                values = self.measured_values(observations, obs)
                hist = p.advance(hist, values, times, tolerance=round(cfg["tolerance_seconds"] / self.config["control_dt"]))
                reward += cfg["reward"]["distance"] * p.reward_distance(observations, hist, active_events, stage) / substeps
                inv = np.zeros(self.batch_size)
                for i, op in enumerate(p.formula.ops):
                    if op == "G" and p.formula.windows[i, 0] <= start and not (stage.get("pickup_mode") == "approach" and i != 0):
                        inv += np.asarray(hist.scores[..., i]) < 0
                    elif op == "U" and p.formula.windows[i, 1] <= horizon:
                        inv += (np.asarray(hist.prefix[..., i]) < 0) & (np.asarray(hist.scores[..., i]) < 0)
                reward += cfg["reward"]["invariance"] * inv / substeps
            progress = grounded_progress(hist, active_events)
            reward += cfg["reward"]["progress"] * (progress - before)
            rho = np.min(np.asarray(self._active_scores(hist, horizon)), axis=-1)
            # Stepwise Eq. (4) matches the original car reward: completion
            # continues to earn Rsucc while its safety certificate remains
            # valid. Original-formula success at unrelated times is excluded.
            reward += (completion_bonus(hist, rho, active_events, cfg["reward"]["success"])
                       * (np.asarray(hist.step) >= success_start_step))
            terminal = start + substeps >= horizon
            if terminal:
                reward += cfg["reward"]["terminal_robustness"] * np.clip(rho, -100, 100)
            transitions.append({**data, "reward": jnp.asarray(reward * cfg["reward"]["scale"], jnp.float32),
                                "done": jnp.full((self.batch_size,), terminal)})
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *transitions)
        rho = np.min(np.asarray(self._active_scores(hist, horizon)), axis=-1)
        self.collection_diagnostics = {"training_obstacle_scale_xy": self.training_obstacle_scale_xy,
                                       "training_obstacle_scale_z": self.training_obstacle_scale_z,
                                       "deterministic": deterministic, "fraction_ever_held": float(ever_held.mean()),
                                       "time_selection": "critic_argmax_64_per_case" if select_times else "training_mixture",
                                       "mean_minimum_tcp_height_m": float(minimum_tcp_z.mean()),
                                       "mean_maximum_payload_height_m": float(maximum_object_z.mean()),
                                       "maximum_payload_height_m": float(maximum_object_z.max())}
        rotation = np.asarray([o["object_rotation"] for o in observations])
        position = np.asarray([o["object_position"] for o in observations])
        half = np.asarray(self.config["manipulation"]["object"]["size"]) / 2
        tabletop = self.config["table"]["center"][2] + self.config["table"]["half_size"][2]
        self.collection_diagnostics.update(
            mean_terminal_payload_tilt_deg=float(np.rad2deg(np.arccos(np.clip(rotation[:, 2, 2], -1, 1))).mean()),
            mean_terminal_payload_bottom_m=float((position[:, 2] - np.abs(rotation[:, 2, :]) @ half - tabletop).mean()),
            fraction_terminal_supported=float(np.mean([o["supported"] for o in observations])))
        self.collection_diagnostics.update(curriculum_task=stage["name"],
            safety_pass_rate=float(np.mean(np.asarray(hist.scores[:, 0]) >= 0)),
            pickup_or_curriculum_pass_rate=float(np.mean(np.asarray(hist.scores[:, 1]) >= 0)),
            time_grounded_completion_rate=float(np.mean(grounded_progress(hist, active_events) == active_events)),
            mean_latent_action=np.asarray(stacked["latent"]).mean((0, 1)).tolist(),
            clause_mean_scores=[float(v) if np.isfinite(v) else None for v in np.asarray(hist.scores).mean(0)])
        progress = grounded_progress(hist, active_events)
        seconds = np.asarray(times) * self.config["control_dt"]
        self.collection_diagnostics.update(
            time_grounded_prefix_pass_rates=[float(np.mean(progress >= k)) for k in range(1, active_events + 1)],
            ordered_active_time_rate=float(np.mean(np.asarray(ordered_time_mask(times, active_events)))),
            allocation_seconds_min=seconds.min(0).tolist(),
            allocation_seconds_mean=seconds.mean(0).tolist(),
            allocation_seconds_max=seconds.max(0).tolist())
        if "placement_opening_reference_min_m" in stage:
            native_terminal = native_batch_predicates(self.config, observations)
            self.collection_diagnostics.update(
                opening_reference_curriculum=True,
                opening_reference_goal_m=float(stage["placement_opening_reference_min_m"]),
                mean_terminal_opening_reference_m=float(np.asarray(obs["opening_reference"]).mean()),
                mean_terminal_actual_min_finger_m=float(np.min(np.asarray(obs["fingers"]), axis=-1).mean()),
                **{f"terminal_original_placed_{self.config['manipulation']['place']}_pass_rate":
                    float(np.mean(native_terminal[:, 8] >= 0))})
        return stacked, rho, times, float(acceptance), observations, hist

    def validate_deployed(self):
        """Validate deployed."""
        cfg = self.config["tgpo"]["curriculum"]
        minimum = cfg["full_task_minimum_iterations"] if self.stage == self.final_stage else cfg["minimum_iterations"]
        self.stage_validation_passes = 0
        self.validation_batch_rates = []
        self.last_deployed_validation = {"iteration": int(self.iteration),
            "curriculum_task": self.stage_spec()["name"], "batches": []}
        for _ in range(2):
            _, rho, _, _, _, history = self.collect(deterministic=True, select_times=True)
            accepted = rho >= 0
            stage = self.stage_spec()
            if ("carry_upright_angle_deg" in stage or "placement_transport_upright_angle_deg" in stage
                    or cfg.get("require_grounded_progress", False)):
                # This offline lesson teaches the time-conditioned reference,
                # so a pose reached only before the selected event is not
                # enough. Elite ranking and formal STL success remain raw rho.
                selected = grounded_progress(history, stage["active_events"]) == stage["active_events"]
                self.collection_diagnostics.update(
                    offline_prefix_formula_pass_rate=float(np.mean(accepted)),
                    selected_time_pose_certificate_pass_rate=float(np.mean(selected)),
                    validation_requires_pose_certificate=True)
                accepted = accepted & selected
            rate = float(np.mean(accepted))
            self.last_deployed_validation["batches"].append({"success_rate": rate,
                "diagnostics": json.loads(json.dumps(self.collection_diagnostics))})
            self.validation_batch_rates.append(rate)
            if rate < cfg["promotion_success_rate"]:
                break
            self.stage_validation_passes += 1
            if self.stage_iterations < minimum:
                break
        return min(self.validation_batch_rates)

    def ready_for_evaluation(self, record):
        """Readiness is measured with the deployed policy, not exploration.

        Uniform/MH exploration intentionally includes bad time allocations and
        noisy actions. Its success rate remains a diagnostic; formal admission
        instead requires two frozen-policy batches and five complete native
        development trials, followed by untouched held-out evaluation cases.
        """
        curriculum = self.config["tgpo"]["curriculum"]
        rate = record.get("deterministic_validation_success_rate")
        return (self.stage == self.final_stage
                and self.iteration >= self.closed_loop_retry_after_iteration
                and self.stage_iterations >= curriculum["full_task_minimum_iterations"]
                and self.stage_validation_passes >= 2
                and rate is not None and rate >= curriculum["promotion_success_rate"])

    def optimize_minibatch(self, batch, update_actor=True):
        actor, self.critic, loss = self.update(self.actor, self.critic, batch)
        if update_actor:
            self.actor = actor
        else:
            # Preserve both policy parameters and its complete Adam state.
            loss = loss.at[0].set(0.)
        return loss

    def train_iteration(self):
        cfg = self.config["tgpo"]
        calibrating = self.critic_calibration is not None and self.critic_calibration["remaining_updates"] > 0
        self.last_update_kind = "critic_only_calibration" if calibrating else "PPO"
        data, rho, times, acceptance, obs, history = self.collect()
        adv, target = generalized_advantage(data["reward"], data["value"], jnp.zeros(self.batch_size), data["done"],
                                           cfg["gamma"], 1. if calibrating else cfg["gae_lambda"])
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        dataset = {k: data[k] for k in ("features", "latent", "old_log_prob")}
        dataset.update(advantage=adv, target=target)
        dataset = {k: v.reshape((-1,) + v.shape[2:]) for k, v in dataset.items()}
        n = len(dataset["target"])
        groups = balanced_minibatches(np.arange(n),cfg["minibatch_size"])
        self.optimizer_batching = {"revision":"balanced-v1", "minibatches_per_epoch":len(groups),
            "minimum_size":min(map(len,groups)),"maximum_size":max(map(len,groups))}
        losses = []
        for _ in range(cfg["ppo_epochs"]):
            self.key, kp = jax.random.split(self.key)
            indices = np.asarray(jax.random.permutation(kp, n))
            for ids in balanced_minibatches(indices,cfg["minibatch_size"]):
                # Last minibatch is real data; no duplicate samples or masks.
                loss = self.optimize_minibatch({k:v[ids] for k,v in dataset.items()}, update_actor=not calibrating)
                losses.append(np.asarray(loss))
        self.elite_times, self.elite_scores = rho_ranked_elites(self.elite_times, self.elite_scores, times, rho)
        self.iteration += 1
        if calibrating:
            self.critic_calibration["remaining_updates"] -= 1
        else:
            self.stage_iterations += 1
        # Validation describes the parameters that were actually checked.
        # A later PPO update cannot inherit their formal-admission evidence.
        self.stage_validation_passes = 0
        self.validation_batch_rates = []
        record = {"iteration": self.iteration, "curriculum_stage": self.stage,
                  "stage_iterations": self.stage_iterations, "task_prefix_seconds": self.stage_spec()["horizon_seconds"],
                  "native_training_episodes": self.batch_size, "training_success_rate": float(np.mean(rho >= 0)),
                  "training_mean_rho": float(np.mean(rho)), "return": float(data["reward"].sum(0).mean()),
                  "actor_loss": float(np.mean(losses, axis=0)[0]), "critic_loss": float(np.mean(losses, axis=0)[1]),
                  "mcmc_acceptance": acceptance,
                  "deterministic_validation_success_rate": None, "promoted": False}
        record["curriculum_task"] = self.stage_spec()["name"]
        progress = grounded_progress(history, self.stage_spec()["active_events"])
        record["training_grounded_success_rate"] = float(np.mean(
            (rho >= 0) & (progress == self.stage_spec()["active_events"])))
        record["training_obstacle_scale_xy"] = self.training_obstacle_scale_xy
        record["training_obstacle_scale_z"] = self.training_obstacle_scale_z
        curriculum = cfg["curriculum"]
        minimum = (curriculum["full_task_minimum_iterations"] if self.stage == self.final_stage
                   else curriculum["minimum_iterations"])
        # Check the actual frozen actor/critic at the calibration boundary.
        # Waiting for another PPO update can invalidate calibrated time
        # selection before it is ever measured. Calibration still contributes
        # zero actor updates and cannot bypass either lesson's minimum.
        calibration_ready = (calibrating and self.critic_calibration["remaining_updates"] == 0
                             and self.stage_iterations >= minimum)
        periodic_validation = not calibrating and self.stage_iterations % curriculum["evaluate_every"] == 0
        if periodic_validation or calibration_ready:
            rate = self.validate_deployed()
            record["deterministic_validation_success_rate"] = rate
            # Exploration deliberately includes poor time allocations and
            # noisy actions. Lesson promotion evaluates the deployed policy;
            # formal acceptance remains the independent original full trace.
            ready = (self.stage_iterations >= curriculum["minimum_iterations"] and self.stage_validation_passes >= 2)
            if self.stage < self.final_stage and ready:
                self.stage += 1; self.stage_iterations = 0
                self.stage_validation_passes = 0
                self.elite_scores = jnp.full_like(self.elite_scores, -jnp.inf)
                record["promoted"] = True
                self.queue_entry_critic_calibration()
            elif self.stage == self.final_stage:
                self.best_native_success = max(self.best_native_success, rate)
                self.full_task_validation_rate = rate
        append_training_record(self.output / "metrics.csv", record)
        self.save(record)
        if record["promoted"]:
            with zipfile.ZipFile(self.output / "checkpoints.zip", "a", zipfile.ZIP_DEFLATED) as archive:
                for name in ("checkpoint.msgpack", "report.json"):
                    archive.write(self.output / name, f"completed_prefix_{record['curriculum_stage']}/{name}")
        return record

    def save(self, record):
        payload = {"actor": serialization.to_state_dict(self.actor), "critic": serialization.to_state_dict(self.critic),
                   "key": np.asarray(self.key), "iteration": self.iteration, "stage": self.stage,
                   "stage_iterations": self.stage_iterations, "elite_times": np.asarray(self.elite_times),
                   "elite_scores": np.asarray(self.elite_scores), "rng_state": json.dumps(self.rng.bit_generator.state),
                   "config_json": json.dumps(self.config, sort_keys=True), "fingerprint": self.fingerprint}
        payload.update(source_sha256=self.sources, full_task_validation_rate=self.full_task_validation_rate)
        payload["closed_loop_retry_after_iteration"] = self.closed_loop_retry_after_iteration
        payload["reward_revision"] = REWARD_REVISION
        payload.update(validation_revision=VALIDATION_REVISION, stage_validation_passes=self.stage_validation_passes,
                       validation_batch_rates=self.validation_batch_rates)
        payload["feedback_revision"] = FEEDBACK_REVISION
        payload["critic_calibration"] = self.critic_calibration
        payload["entry_critic_warmup"] = self.entry_critic_warmup
        payload["sampler_revision"] = SAMPLER_REVISION
        payload["last_deployed_validation"] = self.last_deployed_validation
        temporary = self.output / ".checkpoint.tmp"
        temporary.write_bytes(serialization.msgpack_serialize(payload))
        temporary.replace(self.output / "checkpoint.msgpack")
        report = {"status": "training", "scope": "native MuJoCo PPO, offline task curriculum; not formal 20-trial results",
                  "reference_fallback": "none", "current": record, "config": self.config,
                  "source_sha256": self.sources, "training_reward_revision": REWARD_REVISION,
                  "collection_diagnostics": self.collection_diagnostics,
                  "curriculum_task": self.stage_spec()["name"],
                  "full_task_trained": self.stage == self.final_stage and self.stage_iterations > 0,
                  "full_task_validation_rate": self.full_task_validation_rate, "evaluation_completed": False}
        report.update(validation_revision=VALIDATION_REVISION, stage_validation_passes=self.stage_validation_passes,
                      validation_batch_rates=self.validation_batch_rates,
                      critic_calibration=self.critic_calibration, last_update_kind=self.last_update_kind,
                      sampler_revision=SAMPLER_REVISION, optimizer_batching=self.optimizer_batching,
                      lesson_promotion="Two independent deployed-policy batches on the same frozen weights at threshold; exploration rate is diagnostic")
        report["entry_critic_warmup"] = self.entry_critic_warmup
        report["feedback_revision"] = FEEDBACK_REVISION
        report["last_deployed_validation"] = self.last_deployed_validation
        temp_report = self.output / ".report.tmp"
        temp_report.write_text(json.dumps(report, indent=2) + "\n")
        temp_report.replace(self.output / "report.json")


    def restore(self):
        """Restore the complete state of this training run."""
        payload = serialization.msgpack_restore((self.output / "checkpoint.msgpack").read_bytes())
        if payload["fingerprint"] != self.fingerprint or payload["source_sha256"] != self.sources:
            raise ValueError("Resume requires the same training configuration and source files")
        self.actor = serialization.from_state_dict(self.actor, payload["actor"])
        self.critic = serialization.from_state_dict(self.critic, payload["critic"])
        self.key = jnp.asarray(payload["key"])
        self.iteration, self.stage, self.stage_iterations = payload["iteration"], payload["stage"], payload["stage_iterations"]
        self.elite_times = jnp.asarray(payload["elite_times"])
        self.elite_scores = jnp.asarray(payload["elite_scores"])
        self.rng.bit_generator.state = json.loads(payload["rng_state"])
        self.critic_calibration = payload.get("critic_calibration")
        self.entry_critic_warmup = int(payload.get("entry_critic_warmup", 0))
        self.full_task_validation_rate = float(payload.get("full_task_validation_rate", -1.))
        self.closed_loop_retry_after_iteration = int(payload.get("closed_loop_retry_after_iteration", 0))
        self.stage_validation_passes = int(payload.get("stage_validation_passes", 0))
        self.validation_batch_rates = list(payload.get("validation_batch_rates", []))
        self.last_deployed_validation = payload.get("last_deployed_validation")
