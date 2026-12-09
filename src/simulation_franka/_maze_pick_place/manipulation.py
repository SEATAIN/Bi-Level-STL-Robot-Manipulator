"""Native contact plant for the five-region manipulation task.

All executed payload motion comes from mj_step. No weld, pose assignment after
reset, inverse kinematics, task-stage controller, or safe-plan continuation is
present here. Actions are seven joint velocities plus a configured gripper
coordinate (opening velocity by default, or a centered target aperture).
"""
import mujoco
import numpy as np

from .scene import make_manipulation_model
from .design import _tool_geometry, _tool_edge_clearance
from .task_contract import pair_margins, contact_gate


PREDICATES = ("S", "near_A", "picked", "held", "lower_lane", "B", "C",
              "outside_D", "placed_D", "stable_D", "at_E", "released")


def target_roles(config):
    """Fixed five-role feature layout, independent of scene target labels.

    A single carry checkpoint occupies both carry slots. This preserves the
    learned network width without inventing an extra physical waypoint.
    """
    m = config["manipulation"]
    checkpoints = m["checkpoints"]
    if not 1 <= len(checkpoints) <= 2:
        raise ValueError("Manipulation requires one or two carry checkpoints")
    return (m["pickup"], checkpoints[0], checkpoints[-1], m["place"], m["finish"])


def predicate_names(config):
    pickup, first, second, place, finish = target_roles(config)
    return ("S", f"near_{pickup}", "picked", "held", "lower_lane", first,
            second if second != first else "carry_checkpoint_2",
            f"outside_{place}", f"placed_{place}", f"stable_{place}",
            f"at_{finish}", "released")


def finger_reference_velocity(config, command, opening_reference, *, xp=np):
    """Map a policy coordinate to the existing rate-limited reference servo.

    Position mode uses a centered [-.04,.04] coordinate for a [0,.04] m
    single-finger target. The returned reference velocity is also the previous
    action observation. This mapping has no task, clock or contact branches.
    Velocity mode retains the original arithmetic for existing checkpoints.
    """
    runtime = config.get("manipulation_runtime", {})
    mode = runtime.get("finger_command_mode", "velocity")
    speed = runtime.get("finger_speed_m_s", .04)
    if mode == "velocity":
        return xp.clip(command, -speed, speed)
    if mode != "position":
        raise ValueError("finger_command_mode must be velocity or position")
    target = .5 * (xp.clip(command, -.04, .04) + .04)
    velocity = xp.clip((target - opening_reference) / config["control_dt"], -speed, speed)
    # Match the learned native mapping: references start as float64, while
    # sampled policy commands and their physical velocities are float32.
    return xp.asarray(velocity, dtype=xp.result_type(command, xp.float32))


class ManipulationScene:
    def __init__(self, config, model=None):
        self.config = config
        self.model = make_manipulation_model(config) if model is None else model
        self.data = mujoco.MjData(self.model)
        self.dt = float(config["control_dt"])
        ratio = self.dt / self.model.opt.timestep
        if ratio < 1 or not np.isclose(ratio, round(ratio)):
            raise ValueError("control_dt must be an integer multiple of physics_dt")
        self.substeps = round(ratio)
        self.limits = self.model.jnt_range[:7].copy()
        self.tool_vertices = _tool_geometry(self.model)
        self.tool_radius_m = self._tool_radius_bound()
        self.payload_body = self.model.body(config["manipulation"]["object"]["name"]).id
        self.payload_geom = self.model.geom("payload_box").id
        self.table_geom = self.model.geom("table").id
        self.finger_bodies = [self.model.body(n).id for n in ("left_finger", "right_finger")]
        self.finger_geoms = [{g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == b}
                             for b in self.finger_bodies]
        self.finger_by_geom = np.full(self.model.ngeom, -1, int)
        for k, geoms in enumerate(self.finger_geoms):
            self.finger_by_geom[list(geoms)] = k
        self.moving_geoms = self.model.body_weldid[self.model.geom_bodyid] != 0
        self.obstacle_geoms = {self.model.geom(o["name"]).id for o in config["obstacles"]}
        self.qadr = int(self.model.jnt_qposadr[self.model.joint("payload_free").id])
        self.vadr = int(self.model.jnt_dofadr[self.model.joint("payload_free").id])
        self.distance_pairs = self._distance_pairs()
        self.pair_margins = pair_margins(self.model, self.distance_pairs, config)
        from .collision import NativeEnvelopes
        self.envelopes = NativeEnvelopes(self.model, self.distance_pairs,
            config.get("collision_geometry", {}).get("convex_face_mesh_pairs", ()),
            config.get("collision_geometry", {}).get("convex_face_world_meshes", ()),
            mesh_box_refinement_pairs=config.get("collision_geometry", {}).get("convex_face_mesh_box_pairs", ()),
            mesh_box_max_axes=config.get("collision_geometry", {}).get("convex_face_mesh_box_max_axes", 64),
            convex_face_max_axes=config.get("collision_geometry", {}).get("convex_face_max_axes", 16),
            mesh_box_edge_max_axes=config.get("collision_geometry", {}).get("convex_face_mesh_box_edge_max_axes", 0))
        self.initial_qpos = self.model.qpos0.copy()
        # Generate near contacts without moving the physical force boundary:
        # MuJoCo uses includemargin = margin - gap = 0. Geometry is unchanged.
        self.model.geom_margin[:] = config["collision_margin"]
        self.model.geom_gap[:] = config["collision_margin"]
        self.reset()

    def _tool_radius_bound(self):
        """Exact vertex sphere over the finger interval, independent of arm pose.

        The TCP and hand are rigidly connected, and each finger translates
        linearly. Vertex distance is convex in its finger coordinate, so the
        maximum over [0,.04] occurs at an endpoint. Soft-limit overtravel is
        added separately at each measurement. This bound only skips a vertex
        transform when it provably cannot affect the minimum safety margin.
        """
        probe = mujoco.MjData(self.model)
        radius = 0.
        for opening in (0., .04):
            probe.qpos[7:9] = opening
            mujoco.mj_kinematics(self.model, probe)
            tcp = probe.site("tcp").xpos
            for gid, vertices in self.tool_vertices:
                points = vertices @ probe.geom_xmat[gid].reshape(3, 3).T + probe.geom_xpos[gid]
                radius = max(radius, float(np.linalg.norm(points - tcp, axis=-1).max()))
        return radius + 1e-8

    def _distance_pairs(self):
        """MuJoCo's collision-affinity/body filters, minus intentional contacts."""
        m = self.model
        active = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
        excluded = {int(x) for x in m.exclude_signature}
        parent_filter = not (m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
        pairs = []
        for k, a in enumerate(active):
            for b in active[k + 1:]:
                if not ((m.geom_contype[a] & m.geom_conaffinity[b]) or (m.geom_contype[b] & m.geom_conaffinity[a])):
                    continue
                ba, bb = map(int, m.geom_bodyid[[a, b]])
                wa, wb = map(int, m.body_weldid[[ba, bb]])
                signature = (min(ba, bb) << 16) + max(ba, bb)
                if wa == wb or signature in excluded:
                    continue
                pa, pb = int(m.body_weldid[m.body_parentid[wa]]), int(m.body_weldid[m.body_parentid[wb]])
                if parent_filter and ((wb != 0 and pa == wb) or (wa != 0 and pb == wa)):
                    continue
                if self.payload_geom in (a, b):
                    other = b if a == self.payload_geom else a
                    if other == self.table_geom or any(other in g for g in self.finger_geoms):
                        continue
                pairs.append((a, b))
        return pairs

    def geometric_clearance(self):
        return float((self.envelopes.clearances(self.data) - self.pair_margins).min())

    def reset(self, q=None, object_xy_offset=None):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.initial_qpos
        self.data.qpos[:7] = self.config["home"] if q is None else q
        self.data.qpos[7:9] = .04
        if object_xy_offset is not None:
            self.data.qpos[self.qadr:self.qadr + 2] += object_xy_offset
        mujoco.mj_forward(self.model, self.data)
        gains = self.model.actuator_gainprm[:7, 0]
        self.reference = np.clip(self.data.qpos[:7] + self.data.qfrc_bias[:7] / gains,
                                 self.limits[:, 0] + .01, self.limits[:, 1] - .01)
        self.opening_reference = .04
        self.last_velocity = np.zeros(8)
        self.data.ctrl[:] = np.r_[self.reference, 255.]
        self.previous_relative = None
        self.grasp_age = 0.
        self.forbidden = []
        self.minimum_safety = np.inf
        self.task_step = 0
        self._evidence()
        return self.observe()

    def _contacts(self):
        contacts = self.data.contact
        pairs, distances = contacts.geom, contacts.dist
        forces = np.zeros(2)
        payload = np.any(pairs == self.payload_geom, axis=1)
        other = np.where(pairs[:, 0] == self.payload_geom, pairs[:, 1], pairs[:, 0])
        support = payload & (other == self.table_geom)
        finger = self.finger_by_geom[other]
        grasp = payload & (finger >= 0)
        for i in np.flatnonzero(grasp & (distances <= 0)):
            wrench = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, int(i), wrench)
            forces[finger[i]] += max(0., wrench[0])
        # Identical contact rules, evaluated together without per-contact
        # Python proxies. Preserve native contact order in the failure record.
        include = ~(support | grasp) & np.any(self.moving_geoms[pairs], axis=1)
        margins = distances - pair_margins(self.model, pairs, self.config)
        minimum = float(np.min(margins[include])) if np.any(include) else np.inf
        forbidden = []
        for i in np.flatnonzero(include & (margins < -1e-8)):
            a, b = map(int, pairs[i])
            forbidden.append({"geoms": [self.model.geom(a).name, self.model.geom(b).name],
                              "distance": float(distances[i]), "physical_contact": bool(distances[i] <= 0)})
        return forces, bool(np.any(support & (distances <= .0005))), forbidden, minimum

    def _evidence(self, elapsed=None):
        d = self.data
        tcp = d.site("tcp").xpos.copy()
        rotation = d.site("tcp").xmat.reshape(3, 3)
        payload = d.xpos[self.payload_body].copy()
        relative = rotation.T @ (payload - tcp)
        self.finger_forces, self.support, contacts, clearance = self._contacts()
        elapsed = self.model.opt.timestep if elapsed is None else elapsed
        relative_speed = (0. if self.previous_relative is None else
                          np.linalg.norm(relative - self.previous_relative) / elapsed)
        self.previous_relative = relative
        # Thresholds are operational definitions of grasp evidence, not a
        # controller: both real finger forces and bounded relative motion.
        self.grasp_evidence = bool(np.all(self.finger_forces > .02)
                                   and np.linalg.norm(relative) < .04 and relative_speed < .05)
        self.grasp_age = self.grasp_age + elapsed if self.grasp_evidence else 0.
        self.held = self.grasp_evidence and self.grasp_age >= .05 - 1e-9
        self.relative_speed = relative_speed
        self.forbidden.extend(contacts)
        height = tcp[2]
        low, high = self.config["task"]["tcp_height"]
        height_margin = min(height - low, high - height)
        xy = tcp[:2]
        workspace = self.config["workspace"]
        xy_margin = min(np.min(xy - workspace["xy_min"]), np.min(np.asarray(workspace["xy_max"]) - xy))
        obj = self.config["manipulation"]["object"]
        object_rotation = d.xmat[self.payload_body].reshape(3, 3)
        extent = np.abs(object_rotation) @ (np.asarray(obj["size"]) / 2)
        area = self.config["operating_area"]
        object_edge = min(np.min(payload[:2] - extent[:2] - area["xy_min"]),
                          np.min(np.asarray(area["xy_max"]) - payload[:2] - extent[:2]))
        joint = min(np.min(d.qpos[:7] - self.limits[:, 0]), np.min(self.limits[:, 1] - d.qpos[:7]))
        minimum = min(clearance, height_margin, xy_margin, object_edge, joint)
        # A vertex in the tool sphere cannot be closer to a table edge than
        # this lower bound. If it exceeds the other constraints' minimum,
        # the full mesh transform would leave the exact minimum unchanged.
        overtravel = max(0., -float(d.qpos[7:9].min()), float(d.qpos[7:9].max()) - .04)
        tcp_edge = min(np.min(xy - area["xy_min"]), np.min(np.asarray(area["xy_max"]) - xy))
        edge_bound = tcp_edge - self.tool_radius_m - overtravel - area["tool_edge_margin"]
        if edge_bound < minimum:
            edge = _tool_edge_clearance(d, self.tool_vertices, area) - area["tool_edge_margin"]
            minimum = min(minimum, edge)
        self.instant_safety = minimum
        self.minimum_safety = min(self.minimum_safety, self.instant_safety)

    def observe(self, evaluate_geometry=True):
        d = self.data
        # Near-contact detection at each physics substep certifies the sign
        # between control-grid samples used for reported rho.
        # Absence of a contact alone is not a quantitative distance estimate.
        if evaluate_geometry:
            clearance = self.geometric_clearance()
            self.instant_safety = min(self.instant_safety, clearance)
            self.minimum_safety = min(self.minimum_safety, clearance)
        position = d.xpos[self.payload_body].copy()
        rotation = d.xmat[self.payload_body].reshape(3, 3).copy()
        tcp = d.site("tcp").xpos.copy()
        tcp_rotation = d.site("tcp").xmat.reshape(3, 3).copy()
        return {"time": self.task_step * self.dt, "q": d.qpos[:7].copy(), "dq": d.qvel[:7].copy(),
                "fingers": d.qpos[7:9].copy(), "finger_velocity": d.qvel[7:9].copy(),
                "reference": self.reference.copy(), "opening_reference": self.opening_reference,
                "previous_action": self.last_velocity.copy(), "tcp": tcp, "tcp_rotation": tcp_rotation,
                "object_position": position, "object_rotation": rotation,
                "object_velocity": d.qvel[self.vadr:self.vadr + 3].copy(),
                "finger_forces": self.finger_forces.copy(), "supported": bool(self.support),
                "held": bool(self.held), "grasp_age": self.grasp_age,
                "relative_speed": self.relative_speed, "safety": self.instant_safety,
                "step_safety": self.minimum_safety, "forbidden_contacts": list(self.forbidden),
                "qpos": d.qpos.copy(), "qvel": d.qvel.copy()}

    def step(self, action):
        action = np.asarray(action, float)
        if action.shape != (8,) or not np.isfinite(action).all():
            raise ValueError("Expected seven joint velocities and one gripper command, all finite")
        cfg = self.config
        joint = np.clip(action[:7], -cfg["joint_speed_limit"], cfg["joint_speed_limit"])
        bound = cfg["joint_acceleration_limit"] * self.dt
        joint = np.clip(joint, self.last_velocity[:7] - bound, self.last_velocity[:7] + bound)
        finger = finger_reference_velocity(cfg, action[7], self.opening_reference)
        goal = self.reference + self.dt * joint
        error = cfg["reference_error_limit"]
        goal = np.clip(np.clip(goal, self.data.qpos[:7] - error, self.data.qpos[:7] + error),
                       self.limits[:, 0] + .01, self.limits[:, 1] - .01)
        opening = np.clip(self.opening_reference + self.dt * finger, 0., .04)
        start, start_open = self.reference.copy(), self.opening_reference
        self.forbidden = []
        self.minimum_safety = np.inf
        for k in range(self.substeps):
            fraction = (k + 1) / self.substeps
            self.data.ctrl[:7] = start + fraction * (goal - start)
            self.data.ctrl[7] = 255 * (start_open + fraction * (opening - start_open)) / .04
            mujoco.mj_step(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
            self._evidence()
        self.reference, self.opening_reference = goal, float(opening)
        self.last_velocity = np.r_[joint, finger]
        self.task_step += 1
        return self.observe()


def native_batch_predicates(config, observations):
    """Vectorize the scalar native predicates without reducing input precision.

    Use the original native observations, rather than the float32 network
    inputs. vecdot preserves each row's scalar dot reduction; only the final
    predicate array is cast to float32, as in measured_predicates.
    The scalar function remains the independent execution/acceptance path.
    """
    m = config["manipulation"]
    centers = dict(zip(config["target_names"], np.asarray(config["target_centers"])))
    pickup, first, second, place, finish = target_roles(config)
    scale = config["task"]["distance_scale"]

    def array(name):
        return np.asarray([o[name] for o in observations])

    def norm(value):
        return np.sqrt(np.vecdot(value, value))

    tcp, obj, rotation = array("tcp"), array("object_position"), array("object_rotation")
    half = np.asarray(m["object"]["size"]) / 2
    bottom = obj[:, 2] - np.vecdot(np.abs(rotation[:, 2, :]), half)
    held = np.where(array("held"), 1., -1.)
    finger_touch = np.any(array("finger_forces") > .02, axis=-1)
    open_margin = (np.min(array("fingers"), axis=-1) - .032) / .008
    released = np.minimum(np.minimum(open_margin, -held), np.where(finger_touch, -1., 1.))
    xy = (m["placement_xy_tolerance_m"] - norm(obj[:, :2] - centers[place][:2])) / scale
    z = (m["placement_center_height_tolerance_m"] - np.abs(obj[:, 2] - centers[place][2])) / .005
    speed = (m["placement_speed_tolerance_m_s"] - norm(array("object_velocity"))) / .01
    cosine = np.cos(np.deg2rad(10))
    upright = (rotation[:, 2, 2] - cosine) / (1 - cosine)
    placed = np.minimum.reduce((xy, z, speed, upright, contact_gate(config, array("supported")), released))
    values = (array("step_safety") / scale,
              (m["pickup_guard_radius_m"] - norm(tcp[:, :2] - centers[pickup][:2])) / scale,
              np.minimum(held, (bottom - m["lift_object_bottom_min_m"]) / scale), held,
              -tcp[:, 1] / scale,
              (config["target_radius"] - norm(obj - centers[first])) / scale,
              (config["target_radius"] - norm(obj - centers[second])) / scale,
              (norm(tcp[:, :2] - centers[place][:2]) - m["drop_guard_radius_m"]) / scale,
              placed, placed, (config["target_radius"] - norm(tcp - centers[finish])) / scale,
              np.minimum(released, placed))
    return np.stack(values, axis=-1).astype(np.float32)


def measured_predicates(config, observation):
    """Quantitative atomic predicates from native physics, never from commands."""
    m = config["manipulation"]
    centers = dict(zip(config["target_names"], np.asarray(config["target_centers"])))
    pickup, first, second, place, finish = target_roles(config)
    o = observation
    tcp, obj = o["tcp"], o["object_position"]
    scale = config["task"]["distance_scale"]
    half = np.asarray(m["object"]["size"]) / 2
    bottom = obj[2] - np.abs(o["object_rotation"][2]) @ half
    held = 1. if o["held"] else -1.
    finger_touch = bool(np.any(o["finger_forces"] > .02))
    open_margin = (np.min(o["fingers"]) - .032) / .008
    released = min(open_margin, -held, -1. if finger_touch else 1.)
    xy = (m["placement_xy_tolerance_m"] - np.linalg.norm(obj[:2] - centers[place][:2])) / scale
    z = (m["placement_center_height_tolerance_m"] - abs(obj[2] - centers[place][2])) / .005
    speed = (m["placement_speed_tolerance_m_s"] - np.linalg.norm(o["object_velocity"])) / .01
    upright = (o["object_rotation"][2, 2] - np.cos(np.deg2rad(10))) / (1 - np.cos(np.deg2rad(10)))
    placed = min(xy, z, speed, upright, float(contact_gate(config, o["supported"])), released)
    values = [o["step_safety"] / scale,
              (m["pickup_guard_radius_m"] - np.linalg.norm(tcp[:2] - centers[pickup][:2])) / scale,
              min(held, (bottom - m["lift_object_bottom_min_m"]) / scale), held,
              -tcp[1] / scale,
              (config["target_radius"] - np.linalg.norm(obj - centers[first])) / scale,
              (config["target_radius"] - np.linalg.norm(obj - centers[second])) / scale,
              (np.linalg.norm(tcp[:2] - centers[place][:2]) - m["drop_guard_radius_m"]) / scale,
              placed, placed,
              (config["target_radius"] - np.linalg.norm(tcp - centers[finish])) / scale,
              min(released, placed)]
    return np.asarray(values, np.float32)
