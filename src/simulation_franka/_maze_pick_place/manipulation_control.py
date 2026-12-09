"""Manuscript Algorithm 2 for joint/finger actions and a carried payload.

The online forward model approximates servo and grasp dynamics; its contact
predictions are not physical grasp evidence. Every real update replaces them
with MuJoCo measurements. Formal success uses only the native full trace.
MPPI uses the paper's soft penalties and importance-weighted mean. There is
no feasibility filter, best-sample replacement, braking override, IK, safe
continuation, extra distance cost, or extra slew cost.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import ConvexHull

from .collision import (CollisionModel, ConvexFaceRefinement, box_clearance, plane_clearance,
                        convex_face_clearance, convex_edge_clearance)
from .scene import make_model, make_manipulation_model
from .design import _tool_geometry
from .manipulation import finger_reference_velocity, target_roles
from .manipulation_training import ManipulationTGPO
from .mppi import relaxation, importance_control_cost
from .task_contract import finger_table_margin, contact_gate


class Flags(NamedTuple):
    primary: object
    backup: object


class ManipulationPrediction:
    def __init__(self, config):
        self.config = config
        model, _ = make_model(config)  # robot-only envelopes; payload added below
        self.collision = CollisionModel(model, config["collision_margin"],
            finger_table_margin=finger_table_margin(config),
            mesh_refinement_pairs=config.get("collision_geometry", {}).get("convex_face_mesh_pairs", ()),
            world_refinement_meshes=config.get("collision_geometry", {}).get("convex_face_world_meshes", ()),
            convex_face_max_axes=config.get("collision_geometry", {}).get("convex_face_max_axes", 16))
        self.kinematics = self.collision.kinematics
        self.limits = jnp.asarray(model.jnt_range[:7], jnp.float32)
        self.half = jnp.asarray(config["manipulation"]["object"]["size"], jnp.float32) / 2
        self.nonfinger = np.asarray([i for i, g in enumerate(self.collision.geom_ids)
                                    if model.geom_bodyid[g] not in [model.body("left_finger").id, model.body("right_finger").id]])
        self.payload_refinements = []
        self.payload_edge_refinements = []
        mesh_boxes = config.get("collision_geometry", {}).get("convex_face_mesh_box_pairs", ())
        if mesh_boxes:
            # Build hull data once; this auxiliary model never advances physics.
            full_model = make_manipulation_model(config)
            import mujoco
            pairs, indices = [], []
            for pair in mesh_boxes:
                if len(pair) != 2 or pair[1] != "payload_box":
                    raise ValueError("Prediction mesh-box refinement requires the free payload_box")
                matches = [i for i, g in enumerate(self.collision.geom_ids)
                           if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                           and model.mesh(int(model.geom_dataid[g])).name == pair[0]]
                full_matches = [g for g in range(full_model.ngeom)
                                if full_model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                                and full_model.mesh(int(full_model.geom_dataid[g])).name == pair[0]]
                if len(matches) != 1 or len(full_matches) != 1 or matches[0] not in self.nonfinger:
                    raise ValueError("Payload refinement requires one active nonfinger collision mesh")
                pairs.append((full_matches[0], full_model.geom("payload_box").id))
                indices.append((int(np.flatnonzero(self.nonfinger == matches[0])[0]), matches[0]))
            refinement = ConvexFaceRefinement(full_model, pairs, (), mesh_box_pairs=mesh_boxes,
                max_axes=config.get("collision_geometry", {}).get("convex_face_mesh_box_max_axes", 64),
                max_edge_axes=config.get("collision_geometry", {}).get("convex_face_mesh_box_edge_max_axes", 0))
            for (_, ga, gb), (column, robot) in zip(refinement.entries, indices):
                hull, box = refinement.geometry[ga], refinement.geometry[gb]
                self.payload_refinements.append((column, robot, hull["vertices"] - hull["center"],
                                                hull["axes"], box["vertices"], box["axes"]))
                if refinement.max_edge_axes:
                    self.payload_edge_refinements.append((column, robot, hull["vertices"] - hull["center"],
                        refinement.edge_axes[ga], box["vertices"], box["axes"]))
        self.tool = np.asarray([i for i, g in enumerate(self.collision.geom_ids)
                               if model.geom_bodyid[g] in [model.body(n).id for n in ("hand", "left_finger", "right_finger")]])
        offsets, indices = [], []
        self.native_tool_vertex_count = 0
        for gid, vertices in _tool_geometry(model):
            vertices = vertices.astype(float)
            self.native_tool_vertex_count += len(vertices)
            # The first enclosing box is expressed in native geom axes and
            # centred on the mesh's local extrema (zero for native boxes).
            center = (vertices.min(0) + vertices.max(0)) / 2
            # A linear halfspace achieves its extremum at a convex-hull
            # vertex. Interior mesh vertices cannot change the exact table
            # boundary clearance, including at arbitrary finger openings.
            vertices = vertices[ConvexHull(vertices).vertices]
            offsets.append(vertices - center)
            indices.append(np.full(len(vertices), self.collision.geom_ids.index(gid), np.int32))
        self.tool_vertex_offsets = np.concatenate(offsets)
        self.tool_vertex_geoms = np.concatenate(indices)
        self.object_world = np.asarray([i for i, gid in enumerate(self.collision.world_geom_ids)
                                       if model.geom(gid).name not in ("table", "floor")])

    def tool_boundary_clearance(self, boxes, rotations):
        """Native tool vertices against the same table halfspaces as execution.

        Robot/object collision still uses conservative dual OBB envelopes.
        A table boundary uses linear vertex extrema, so adding an enclosing
        box here would introduce an avoidable extra operating-area constraint.
        """
        centers = boxes[..., self.tool_vertex_geoms, 0, :]
        axes = rotations[..., self.tool_vertex_geoms, 0, :, :]
        points = centers + jnp.einsum("...vij,vj->...vi", axes,
            jnp.asarray(self.tool_vertex_offsets, dtype=boxes.dtype), precision="highest")
        area = self.config["operating_area"]
        return jnp.min(jnp.minimum(points[..., :2] - jnp.asarray(area["xy_min"]),
                                   jnp.asarray(area["xy_max"]) - points[..., :2]), axis=(-2, -1))

    def step(self, o, action, offset):
        dt, cfg = self.config["control_dt"], self.config
        prev = o["previous_action"][..., :7]
        speed, acceleration = cfg["joint_speed_limit"], cfg["joint_acceleration_limit"]
        velocity = jnp.clip(jnp.clip(action[..., :7], -speed, speed), prev - acceleration * dt, prev + acceleration * dt)
        reference = o["reference"] + dt * velocity
        reference = jnp.clip(jnp.clip(reference, o["q"] - cfg["reference_error_limit"], o["q"] + cfg["reference_error_limit"]),
                             self.limits[:, 0] + .01, self.limits[:, 1] - .01)
        tau = .1
        alpha = 1 - jnp.exp(-dt / tau)
        ramp = 1 - tau * alpha / dt
        q = o["q"] + alpha * (o["reference"] - offset - o["q"]) + ramp * (reference - o["reference"])
        finger = finger_reference_velocity(cfg, action[..., 7], o["opening_reference"], xp=jnp)
        opening = jnp.clip(o["opening_reference"] + dt * finger, 0., .04)
        poses = self.kinematics.forward(q, o["fingers"])
        tcp, rot = poses.tcp_position, poses.tcp_rotation
        previous_relative = jnp.einsum("...ji,...j->...i", o["tcp_rotation"], o["object_position"] - o["tcp"])
        relative = jnp.einsum("...ji,...j->...i", rot, o["object_position"] - tcp)
        # Geometric contact PROXY only. Real held requires two contact forces
        # and sustained bounded relative motion in ManipulationScene.
        aligned = ((jnp.abs(relative[..., 0]) < .03) & (jnp.abs(relative[..., 1]) < .012)
                   & (jnp.abs(relative[..., 2]) < .025) & (rot[..., 2, 2] < -.9))
        acquire = aligned & (opening < .022)
        held = (o["held"].astype(bool) | acquire) & (opening < .028)
        local = jnp.where(o["held"][..., None].astype(bool), previous_relative, relative)
        relative_rot = jnp.matmul(jnp.swapaxes(o["tcp_rotation"], -1, -2), o["object_rotation"])
        carried_position = tcp + jnp.einsum("...ij,...j->...i", rot, local)
        carried_rotation = jnp.matmul(rot, relative_rot)
        free_velocity = o["object_velocity"] + jnp.array([0., 0., -9.81]) * dt
        free_position = o["object_position"] + dt * free_velocity
        free_extent = jnp.einsum("...j,j->...", jnp.abs(o["object_rotation"][..., 2, :]), self.half)
        supported = free_position[..., 2] <= free_extent
        free_position = free_position.at[..., 2].set(jnp.maximum(free_position[..., 2], free_extent))
        free_velocity = jnp.where(supported[..., None], 0., free_velocity)
        position = jnp.where(held[..., None], carried_position, free_position)
        object_rotation = jnp.where(held[..., None, None], carried_rotation, o["object_rotation"])
        object_velocity = jnp.where(held[..., None], (position - o["object_position"]) / dt, free_velocity)
        fingers = jnp.maximum(opening, jnp.where(held, .015, 0.))
        return {"q": q, "dq": (q - o["q"]) / dt, "reference": reference,
                "fingers": jnp.stack((fingers, fingers), -1), "opening_reference": opening,
                "previous_action": jnp.concatenate((velocity, finger[..., None]), -1),
                "tcp": tcp, "tcp_rotation": rot, "object_position": position, "object_rotation": object_rotation,
                "object_velocity": object_velocity, "held": held.astype(jnp.float32),
                "supported": (supported & ~held).astype(jnp.float32),
                "finger_forces": jnp.broadcast_to(held[..., None].astype(jnp.float32) * .75, held.shape + (2,))}

    def predicates(self, o):
        cfg, m = self.config, self.config["manipulation"]
        q, fingers, tcp, obj, rot = o["q"], o["fingers"], o["tcp"], o["object_position"], o["object_rotation"]
        distance = cfg["task"]["distance_scale"]
        centers = jnp.asarray([cfg["target_centers"][cfg["target_names"].index(n)] for n in target_roles(cfg)])
        robot_clearance = self.collision.clearance(q, fingers).minimum
        boxes, rotations = self.collision.boxes(q, fingers)
        halfs = jnp.asarray(self.collision.half_sizes)
        selected = self.nonfinger
        object_robot = box_clearance(obj[..., None, None, :], rot[..., None, None, :, :], self.half,
                                    boxes[..., selected, :, :], rotations[..., selected, :, :, :], halfs[selected])
        object_robot = jnp.max(object_robot, axis=-1)
        for column, robot_index, vertices, axes, box_vertices, box_axes in self.payload_refinements:
            lower = convex_face_clearance(boxes[..., robot_index, 0, :], rotations[..., robot_index, 0, :, :],
                vertices, axes, obj, rot, box_vertices, box_axes)
            object_robot = object_robot.at[..., column].set(jnp.maximum(object_robot[..., column], lower))
        for column, robot_index, vertices, edges, box_vertices, box_axes in self.payload_edge_refinements:
            lower = convex_edge_clearance(boxes[..., robot_index, 0, :], rotations[..., robot_index, 0, :, :],
                vertices, edges, obj, rot, box_vertices, box_axes)
            object_robot = object_robot.at[..., column].set(jnp.maximum(object_robot[..., column], lower))
        object_robot = jnp.min(object_robot, axis=-1) - cfg["collision_margin"]
        world = self.object_world
        if len(world):
            object_world = box_clearance(obj[..., None, :], rot[..., None, :, :], self.half,
                                         jnp.asarray(self.collision.world_centers)[world],
                                         jnp.asarray(self.collision.world_rotations)[world],
                                         jnp.asarray(self.collision.world_sizes)[world])
            object_world = jnp.min(object_world, axis=-1) - cfg["collision_margin"]
        else:
            object_world = jnp.full_like(obj[..., 0], jnp.inf)
        lo, hi = self.limits[:, 0], self.limits[:, 1]
        joints = jnp.minimum(jnp.min(q - lo, -1), jnp.min(hi - q, -1))
        workspace = cfg["workspace"]
        xy = jnp.minimum(jnp.min(tcp[..., :2] - jnp.asarray(workspace["xy_min"]), -1),
                         jnp.min(jnp.asarray(workspace["xy_max"]) - tcp[..., :2], -1))
        height = jnp.minimum(tcp[..., 2] - cfg["task"]["tcp_height"][0], cfg["task"]["tcp_height"][1] - tcp[..., 2])
        area = cfg["operating_area"]
        tool_edge = self.tool_boundary_clearance(boxes, rotations) - area["tool_edge_margin"]
        obj_extent = jnp.einsum("...ij,j->...i", jnp.abs(rot), self.half)
        obj_edge = jnp.minimum(jnp.min(obj[..., :2] - obj_extent[..., :2] - jnp.asarray(area["xy_min"]), -1),
                               jnp.min(jnp.asarray(area["xy_max"]) - obj[..., :2] - obj_extent[..., :2], -1))
        safety = jnp.minimum(jnp.minimum(robot_clearance, object_robot), jnp.minimum(object_world,
                  jnp.minimum(joints, jnp.minimum(xy, jnp.minimum(height, jnp.minimum(tool_edge, obj_edge)))))) / distance
        held = jnp.where(o["held"] > .5, 1., -1.)
        released = jnp.minimum((jnp.min(fingers, -1) - .032) / .008, -held)
        placed = jnp.minimum((m["placement_xy_tolerance_m"] - jnp.linalg.norm(obj[..., :2] - centers[3, :2], axis=-1)) / distance,
                              (m["placement_center_height_tolerance_m"] - jnp.abs(obj[..., 2] - centers[3, 2])) / .005)
        placed = jnp.minimum(placed, (m["placement_speed_tolerance_m_s"] - jnp.linalg.norm(o["object_velocity"], axis=-1)) / .01)
        placed = jnp.minimum(placed, (rot[..., 2, 2] - np.cos(np.deg2rad(10))) / (1 - np.cos(np.deg2rad(10))))
        placed = jnp.minimum(placed, jnp.minimum(released, contact_gate(cfg, o["supported"], xp=jnp)))
        values = (safety, (m["pickup_guard_radius_m"] - jnp.linalg.norm(tcp[..., :2] - centers[0, :2], axis=-1)) / distance,
                  jnp.minimum(held, (obj[..., 2] - obj_extent[..., 2] - m["lift_object_bottom_min_m"]) / distance), held,
                  -tcp[..., 1] / distance, (cfg["target_radius"] - jnp.linalg.norm(obj - centers[1], axis=-1)) / distance,
                  (cfg["target_radius"] - jnp.linalg.norm(obj - centers[2], axis=-1)) / distance,
                  (jnp.linalg.norm(tcp[..., :2] - centers[3, :2], axis=-1) - m["drop_guard_radius_m"]) / distance,
                  placed, placed, (cfg["target_radius"] - jnp.linalg.norm(tcp - centers[4], axis=-1)) / distance,
                  jnp.minimum(released, placed))
        return jnp.stack(values, -1)


def predicate_initial_slacks(config):
    """Initial predicate slacks for the temporal penalty."""
    penalty = config["bilevel"]["penalty"]
    count = len(config["task_spec"]["clauses"])
    values = np.asarray(penalty.get("initial_slack_by_clause",
                        np.full(count, penalty["initial_slack"])), dtype=float)
    if values.shape != (count,) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("One finite positive initial relaxation slack is required per clause")
    return values.astype(np.float32)


class ManipulationMPPI:
    def __init__(self, config, model):
        cfg = self.config = config
        self.planner = ManipulationTGPO(config, model)
        self.predictor = ManipulationPrediction(config)
        self.formula = self.planner.formula
        self.initial_slacks = jnp.asarray(predicate_initial_slacks(config))
        self.h = cfg["bilevel"]["horizon_steps"]
        self.k = cfg["bilevel"]["samples"]
        self.substeps = round(cfg["tgpo"]["policy_dt"] / cfg["control_dt"])
        if self.h % self.substeps:
            raise ValueError("Prediction horizon must align with ZOH policy sampling")
        for name in ("reference_fallback",):
            if cfg["bilevel"][name] != "none": raise ValueError("Safety continuation is forbidden")
        for name in ("hard_candidate_filter", "weighted_mean_replacement"):
            if cfg["bilevel"].get(name, False): raise ValueError("Non-paper candidate selection is disabled")
        if any(cfg["bilevel"].get(n, 0) != 0 for n in ("noise_correlation", "distance_weight", "slew_weight")):
            raise ValueError("Only independent Gaussian proposals and the paper's cost are enabled")
        self.solve = jax.jit(self._solve)
        self.reference = jax.jit(self._reference)
        self.advance_flags = jax.jit(self._advance_flags)
        self._event_lookup = {i: k for k, i in enumerate(self.formula.event_indices)}

    def empty_flags(self, batch_shape=()):
        shape = batch_shape + (len(self.formula.event_indices),)
        return Flags(jnp.zeros(shape, bool), jnp.zeros(shape, bool))

    def _advance_flags(self, flags, values, step, allocation, observed=False):
        margin = jnp.where(observed, 0., self.config["bilevel"]["penalty"]["margin"])
        primary, backup = flags
        for k, i in enumerate(self.formula.event_indices):
            a, b = self.formula.windows[i]
            h = jnp.min(values[..., self.formula.right[i]], -1)
            if self.formula.ops[i] == "U":
                a = b = allocation[..., k]
            critical = allocation[..., k]
            valid = (step >= a) & (step <= b) & (h >= margin)
            primary = primary.at[..., k].set(primary[..., k] | (valid & (step <= critical)))
            backup = backup.at[..., k].set(backup[..., k] | (valid & (step >= critical)))
        return Flags(primary, backup)

    def penalty(self, values, step, allocation, initial_values, flags):
        cfg = self.config["bilevel"]["penalty"]
        flags = self._advance_flags(flags, values, step, allocation)
        total = jnp.zeros(values.shape[:-1])
        for i, op in enumerate(self.formula.ops):
            a, b = self.formula.windows[i]
            h = jnp.min(values[..., self.formula.right[i]], -1)
            h0 = jnp.min(initial_values[..., self.formula.right[i]], -1) - self.initial_slacks[i]
            if op == "G":
                gamma = relaxation(step, a, h0, cfg["guard_steady"])
                weight = cfg["safety_weight"] if self.formula.clauses[i]["predicate"] == "S" else cfg["goal_weight"]
                total -= weight * jnp.minimum(h - gamma, cfg["cap"]) * (step <= b)
            else:
                k = self._event_lookup[i]
                critical = allocation[..., k]
                if op == "U":
                    left = jnp.min(values[..., self.formula.left[i]], -1)
                    # Exact chosen-time decomposition: G[a,t*] left AND F[t*,t*] right.
                    total -= cfg["safety_weight"] * jnp.minimum(left - cfg["guard_steady"], cfg["cap"]) * (step <= critical)
                    b = critical
                fulfilled = flags.primary[..., k] | flags.backup[..., k]
                primary = (step <= critical) & ~fulfilled
                backup = (step > critical) & (step <= b) & ~fulfilled
                gamma = relaxation(step, critical, h0, cfg["goal_steady"])
                gamma_backup = relaxation(step, b, h0, cfg["goal_steady"])
                total -= cfg["goal_weight"] * jnp.minimum(h - gamma, cfg["cap"]) * primary
                total -= cfg["backup_weight"] * jnp.minimum(h - gamma_backup, cfg["cap"]) * backup
        return flags, total

    def _reference(self,actor,obs,history,allocation,offset):
        def coarse(carry,_):
            o,hist=carry
            features=self.planner._features(o,hist,allocation)
            mean,_=self.planner.actor.apply(actor,features)
            command=self.planner.speed*jnp.tanh(mean)
            def dynamics(o,_):
                after=self.predictor.step(o,command,offset)
                return after,after
            after,states=jax.lax.scan(dynamics,o,None,length=self.substeps)
            values=self.predictor.predicates(states)
            def logical(h,value):
                return self.formula.advance(h,value,allocation,
                    round(self.config['tgpo']['tolerance_seconds']/self.config['control_dt'])),None
            hist,_=jax.lax.scan(logical,hist,values)
            return (after,hist),jnp.broadcast_to(command/self.planner.speed,(self.substeps,8))
        _,reference=jax.lax.scan(coarse,(obs,history),None,length=self.h//self.substeps)
        return reference.reshape((self.h,8))

    def _cost(self, obs, history, flags, allocation, initial_values, offset, raw, nominal, temperature, variance):
        batched=jax.tree.map(lambda a:jnp.broadcast_to(a,(raw.shape[0],)+a.shape),obs)
        f=jax.tree.map(lambda a:jnp.broadcast_to(a,(raw.shape[0],)+a.shape),flags)
        def dynamics(o,command):
            after=self.predictor.step(o,command*self.planner.speed,offset)
            return after,after
        _,states=jax.lax.scan(dynamics,batched,jnp.swapaxes(raw,0,1))
        values=self.predictor.predicates(states)
        def logical(fl,inputs):
            value,step=inputs
            return self.penalty(value,step,allocation,initial_values,fl)
        _,costs=jax.lax.scan(logical,f,(values,history.step+1+jnp.arange(self.h)))
        correction=importance_control_cost(nominal,raw-nominal,temperature,variance,self.config['bilevel']['exploration'])
        return costs.sum(0)+correction

    def _solve(self, obs, history, flags, allocation, initial_values, offset, nominal, key):
        cfg = self.config["bilevel"]
        def iteration(i, carry):
            mean, key = carry
            key, kn = jax.random.split(key)
            temperature = cfg["temperature"] * cfg["shrink"] ** i
            std = cfg["noise_std"] * cfg["shrink"] ** (i / 2)
            epsilon = std * jax.random.normal(kn, (self.k, self.h, 8))
            costs = self._cost(obs, history, flags, allocation, initial_values, offset, mean + epsilon, mean, temperature, std ** 2)
            weights = jax.nn.softmax(-(costs - costs.min()) / temperature)
            return (mean + jnp.sum(weights[:, None, None] * epsilon, 0), key)
        chosen, key = jax.lax.fori_loop(0, cfg["iterations"], iteration, (nominal, key))
        # Only the physical actuator limits are applied by the plant.
        return chosen[0] * self.planner.speed, jnp.concatenate((chosen[1:], jnp.zeros((1, 8))), 0), key
