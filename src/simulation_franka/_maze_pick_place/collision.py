"""Conservative mesh OBB envelopes and JAX separating-axis clearance.

Positive clearance certifies separation of the envelopes at a sampled state.
The value is a lower bound on exterior Euclidean distance, not a mesh distance.
"""
from typing import NamedTuple

import jax
from jax import Array
import jax.numpy as jnp
import numpy as np

from .kinematics import PandaKinematics


class Clearances(NamedTuple):
    world: Array
    self_collision: Array

    @property
    def minimum(self):
        return jnp.minimum(jnp.min(self.world, axis=-1), jnp.min(self.self_collision, axis=-1))


def convex_edge_axes(vertices, maximum):
    """Shape-only angular coverage of hull edges, including harmless diagonals."""
    from scipy.spatial import ConvexHull
    hull = ConvexHull(vertices)
    pairs = sorted({tuple(sorted((int(t[i]), int(t[j]))))
                    for t in hull.simplices for i, j in ((0, 1), (1, 2), (2, 0))})
    axes = np.asarray([vertices[j] - vertices[i] for i, j in pairs])
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    first = np.argmax(np.abs(axes) > 1e-8, axis=-1)
    axes *= np.where(axes[np.arange(len(axes)), first] < 0, -1., 1.)[:, None]
    _, indices = np.unique(np.round(axes, 6), axis=0, return_index=True)
    axes = axes[np.sort(indices)]
    selected, distance = [0], 1 - np.abs(axes @ axes[0])
    while len(selected) < min(maximum, len(axes)):
        index = int(distance.argmax())
        if distance[index] < 1e-10:
            break
        selected.append(index)
        distance = np.minimum(distance, 1 - np.abs(axes @ axes[index]))
    return axes[selected]


class ConvexFaceRefinement:
    """Optional tighter certificates for mesh pairs and mesh/world boxes.

    Projection on ANY unit axis lower-bounds exterior Euclidean distance.
    A subset of convex-hull face normals keeps this test conservative; no
    edge-axis completeness or unreliable mesh-distance query is required.
    It is combined with the existing OBB bound by maximum, never exclusion.
    """
    padding = 5e-6

    def __init__(self, model, pairs, mesh_pairs, max_axes=16, world_mesh_names=(), mesh_box_pairs=(),
                 max_edge_axes=0):
        import mujoco
        from scipy.spatial import ConvexHull
        if isinstance(max_axes, bool) or not isinstance(max_axes, (int, np.integer)) or max_axes < 1:
            raise ValueError("Convex support coverage requires a positive integer axis budget")
        requested = set()
        for pair in mesh_pairs:
            if len(pair) != 2 or not all(isinstance(name, str) and name for name in pair):
                raise ValueError("Convex refinement requires pairs of collision mesh names")
            requested.add(tuple(sorted(pair)))
        world_mesh_names = set(world_mesh_names)
        if any(not isinstance(name, str) or not name for name in world_mesh_names):
            raise ValueError("World refinement requires collision mesh names")
        requested_boxes = set()
        for pair in mesh_box_pairs:
            if len(pair) != 2 or not all(isinstance(name, str) and name for name in pair):
                raise ValueError("Mesh-box refinement requires a collision mesh name and named box geom")
            requested_boxes.add(tuple(pair))
        if requested_boxes and (isinstance(max_axes, bool) or not isinstance(max_axes, (int, np.integer))
                                or not 1 <= max_axes <= 256):
            raise ValueError("Mesh-box face budget must be an integer from1 to256")
        if (isinstance(max_edge_axes, bool) or not isinstance(max_edge_axes, (int, np.integer))
                or not 0 <= max_edge_axes <= 256
                or (max_edge_axes and (not requested_boxes or requested or world_mesh_names))):
            raise ValueError("Edge coverage requires a mesh-box-only refinement and an integer budget from0 to256")
        self.max_edge_axes, self.edge_axes = int(max_edge_axes), {}
        self.entries, self.geometry = [], {}
        found, found_world, found_boxes = set(), set(), set()
        for index, (a, b) in enumerate(pairs):
            a, b = int(a), int(b)
            names = {g: model.mesh(int(model.geom_dataid[g])).name
                     for g in (a, b) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH}
            mesh_pair = tuple(sorted(names.values())) if len(names) == 2 else None
            selected_world = {names[g] for g, other in ((a, b), (b, a))
                              if g in names and names[g] in world_mesh_names
                              and model.geom_type[other] == mujoco.mjtGeom.mjGEOM_BOX
                              and model.body_weldid[model.geom_bodyid[other]] == 0}
            selected_boxes = {(names[g], model.geom(other).name)
                              for g, other in ((a, b), (b, a))
                              if g in names and model.geom_type[other] == mujoco.mjtGeom.mjGEOM_BOX}
            selected_boxes &= requested_boxes
            if mesh_pair not in requested and not selected_world and not selected_boxes:
                continue
            if mesh_pair in requested:
                found.add(mesh_pair)
            found_world.update(selected_world)
            found_boxes.update(selected_boxes)
            self.entries.append((index, a, b))
            for g in (a, b):
                if g in self.geometry:
                    continue
                if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                    from itertools import product
                    self.geometry[g] = {
                        "vertices": np.asarray(list(product((-1., 1.), repeat=3))) * model.geom_size[g],
                        "axes": np.eye(3), "center": np.zeros(3),
                    }
                    continue
                mid = int(model.geom_dataid[g])
                start, count = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
                vertices = model.mesh_vert[start:start + count].astype(np.float64)
                hull = ConvexHull(vertices)
                if np.max(vertices @ hull.equations[:, :3].T + hull.equations[:, 3]) > 1e-7:
                    raise ValueError("Collision mesh is not contained in its computed convex hull")
                axes = hull.equations[:, :3].copy()
                axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
                first = np.argmax(np.abs(axes) > 1e-8, axis=-1)
                axes *= np.where(axes[np.arange(len(axes)), first] < 0, -1., 1.)[:, None]
                _, unique = np.unique(np.round(axes, 6), axis=0, return_index=True)
                axes = axes[np.sort(unique)]
                # Shape-only angular coverage. Dropping normals affects
                # tightness, never the validity of a separation certificate.
                selected = [0]
                distances = 1 - np.abs(axes @ axes[0])
                while len(selected) < min(max_axes, len(axes)):
                    k = int(np.argmax(distances))
                    if distances[k] < 1e-10:
                        break
                    selected.append(k)
                    distances = np.minimum(distances, 1 - np.abs(axes @ axes[k]))
                self.geometry[g] = {
                    "vertices": vertices[hull.vertices], "axes": axes[selected],
                    "center": (vertices.min(0) + vertices.max(0)) / 2,
                }
                if self.max_edge_axes:
                    self.edge_axes[g] = convex_edge_axes(self.geometry[g]["vertices"], self.max_edge_axes)
        if found != requested:
            raise ValueError("Refinement mesh pair is not an active collision pair: " + str(requested - found))
        if found_world != world_mesh_names:
            raise ValueError("World refinement mesh has no active box pair: " + str(world_mesh_names - found_world))
        if found_boxes != requested_boxes:
            raise ValueError("Mesh-box refinement is not an active collision pair: " + str(requested_boxes - found_boxes))

    def apply_native(self, data, gaps):
        """Independent world-coordinate NumPy support projections."""
        for index, a, b in self.entries:
            ga, gb = self.geometry[a], self.geometry[b]
            ra, rb = data.geom_xmat[[a, b]].reshape(2, 3, 3)
            va = ga["vertices"] @ ra.T + data.geom_xpos[a]
            vb = gb["vertices"] @ rb.T + data.geom_xpos[b]
            axes = np.concatenate((ga["axes"] @ ra.T, gb["axes"] @ rb.T))
            axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
            pa, pb = va @ axes.T, vb @ axes.T
            lower = np.maximum(pb.min(0) - pa.max(0), pa.min(0) - pb.max(0)).max() - self.padding
            gaps[index] = max(gaps[index], lower)
            if self.max_edge_axes:
                ea = self.edge_axes.get(a, ga["axes"]) @ ra.T
                eb = self.edge_axes.get(b, gb["axes"]) @ rb.T
                crossed = np.cross(ea[:, None, :], eb[None, :, :]).reshape(-1, 3)
                norms = np.linalg.norm(crossed, axis=-1)
                valid = norms > 1e-6
                if valid.any():
                    axes = crossed[valid] / norms[valid, None]
                    pa, pb = va @ axes.T, vb @ axes.T
                    lower = np.maximum(pb.min(0) - pa.max(0), pa.min(0) - pb.max(0)).max() - self.padding
                    gaps[index] = max(gaps[index], lower)
        return gaps


def convex_face_clearance(ca, ra, va, na, cb, rb, vb, nb):
    """JAX relative-frame support bound, independent of native projections."""
    dtype = ca.dtype
    va, na, vb, nb = (jnp.asarray(x, dtype=dtype) for x in (va, na, vb, nb))
    relative = jnp.matmul(jnp.swapaxes(ra, -1, -2), rb, precision="highest")
    delta = jnp.einsum("...ji,...j->...i", ra, cb - ca, precision="highest")
    points_b = jnp.einsum("...ij,...vj->...vi", relative, vb, precision="highest") + delta[..., None, :]
    axes_b = jnp.einsum("...ij,fj->...fi", relative, nb, precision="highest")
    axes_a = jnp.broadcast_to(na, axes_b.shape[:-2] + na.shape)
    axes = jnp.concatenate((axes_a, axes_b), axis=-2)
    axes /= jnp.linalg.norm(axes, axis=-1, keepdims=True)
    pa = jnp.einsum("vi,...fi->...vf", va, axes, precision="highest")
    pb = jnp.einsum("...vi,...fi->...vf", points_b, axes, precision="highest")
    gaps = jnp.maximum(jnp.min(pb, -2) - jnp.max(pa, -2), jnp.min(pa, -2) - jnp.max(pb, -2))
    return jnp.max(gaps, axis=-1) - ConvexFaceRefinement.padding


def convex_edge_clearance(ca, ra, va, ea, cb, rb, vb, eb):
    """Additional unit support directions; maximum preserves all old bounds.

    Every finite direction is a conservative separation certificate, even
    with an incomplete edge subset. Near-parallel crosses are discarded.
    This affects geometry tightness only, never collision pairs or margins.
    """
    va, ea, vb, eb = (jnp.asarray(x, dtype=ca.dtype) for x in (va, ea, vb, eb))
    relative = jnp.matmul(jnp.swapaxes(ra, -1, -2), rb, precision="highest")
    delta = jnp.einsum("...ji,...j->...i", ra, cb - ca, precision="highest")
    points_b = jnp.einsum("...ij,...vj->...vi", relative, vb, precision="highest") + delta[..., None, :]
    edges_b = jnp.einsum("...ij,fj->...fi", relative, eb, precision="highest")
    axes = jnp.cross(ea[:, None, :], edges_b[..., None, :, :])
    axes = axes.reshape(axes.shape[:-3] + (-1, 3))
    norms = jnp.linalg.norm(axes, axis=-1)
    axes = axes / jnp.maximum(norms[..., None], 1e-20)
    pa = jnp.einsum("vi,...fi->...vf", va, axes, precision="highest")
    pb = jnp.einsum("...vi,...fi->...vf", points_b, axes, precision="highest")
    gaps = jnp.maximum(jnp.min(pb, -2) - jnp.max(pa, -2), jnp.min(pa, -2) - jnp.max(pb, -2))
    return jnp.max(jnp.where(norms > 1e-6, gaps, -jnp.inf), -1) - ConvexFaceRefinement.padding


class NativeEnvelopes:
    """The same conservative dual OBB predicates from measured native poses.

    Pure NumPy world-axis SAT is independent of the JAX relative-axis kernel.
    It also supports a free payload, with intended-contact pairs excluded by
    the caller. This avoids relying on mj_geomDistance's exact-zero regression
    for separated convex meshes in MuJoCo 3.3.5+ (upstream issue #3383).
    Values are envelope separation bounds, NOT exact native mesh distances.
    """
    def __init__(self, model, pairs, mesh_refinement_pairs=(), world_refinement_meshes=(),
                 mesh_box_refinement_pairs=(), mesh_box_max_axes=64, convex_face_max_axes=16,
                 mesh_box_edge_max_axes=0):
        import mujoco
        self.model = model
        self.pairs = np.asarray(pairs, int)
        self.refinement = (ConvexFaceRefinement(model, self.pairs, mesh_refinement_pairs,
                           max_axes=convex_face_max_axes,
                           world_mesh_names=world_refinement_meshes)
                           if mesh_refinement_pairs or world_refinement_meshes else None)
        self.mesh_box_refinement = (ConvexFaceRefinement(model, self.pairs, (), max_axes=mesh_box_max_axes,
                                   mesh_box_pairs=mesh_box_refinement_pairs, max_edge_axes=mesh_box_edge_max_axes)
                                   if mesh_box_refinement_pairs else None)
        self.centers = np.zeros((model.ngeom, 2, 3))
        self.rotations = np.tile(np.eye(3), (model.ngeom, 2, 1, 1))
        self.halves = np.zeros((model.ngeom, 2, 3))
        self.planes = model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
        for g in np.unique(self.pairs):
            if self.planes[g]:
                continue
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, model.geom_quat[g])
            rotation = rotation.reshape(3, 3)
            body = int(model.geom_bodyid[g])
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = model.geom_dataid[g]
                start, count = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
                vertices = model.mesh_vert[start:start + count].astype(float)
                low, high = vertices.min(0), vertices.max(0)
                self.centers[g, 0] = (high + low) / 2
                self.halves[g, 0] = (high - low) / 2 + 1e-6
                bv = vertices @ rotation.T + model.geom_pos[g]
                low, high = bv.min(0), bv.max(0)
                self.centers[g, 1] = (high + low) / 2
                self.halves[g, 1] = (high - low) / 2 + 1e-6
            elif model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                self.halves[g, :] = model.geom_size[g]
                self.centers[g, 1] = model.geom_pos[g]
                self.rotations[g, 1] = rotation
                # Match the existing robot-box rounding envelope; world and
                # free payload boxes retain their exact analytic half extents.
                joint = int(model.body_jntadr[body])
                if body != 0 and joint >= 0 and model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                    self.halves[g] += 1e-6
            else:
                raise ValueError("Only native box/mesh/plane collision geometry is supported")

    def clearances(self, data):
        m = self.model
        body_rot = data.xmat[m.geom_bodyid].reshape(-1, 3, 3)
        first_rot = data.geom_xmat.reshape(-1, 3, 3)
        rotations = np.stack((first_rot, body_rot @ self.rotations[:, 1]), 1)
        first = data.geom_xpos + np.einsum("gij,gj->gi", first_rot, self.centers[:, 0])
        second = data.xpos[m.geom_bodyid] + np.einsum("gij,gj->gi", body_rot, self.centers[:, 1])
        centers = np.stack((first, second), 1)
        a, b = self.pairs.T
        ra, rb = rotations[a, :, None], rotations[b, None, :]
        ra, rb = np.broadcast_arrays(ra, rb)
        # Rotation columns, then all nine cross products, in world axes.
        axes_a, axes_b = ra.swapaxes(-1, -2), rb.swapaxes(-1, -2)
        crossed = np.cross(axes_a[..., :, None, :], axes_b[..., None, :, :]).reshape(ra.shape[:-2] + (9, 3))
        axes = np.concatenate((axes_a, axes_b, crossed), -2)
        norms = np.linalg.norm(axes, axis=-1)
        axes = axes / np.maximum(norms[..., None], 1e-20)
        delta = centers[b, None, :] - centers[a, :, None]
        support_a = np.matmul(axes, ra)
        support_b = np.matmul(axes, rb)
        support_a = np.sum(np.abs(support_a) * self.halves[a, :, None, None, :], -1)
        support_b = np.sum(np.abs(support_b) * self.halves[b, None, :, None, :], -1)
        gaps = np.abs(np.einsum("...ki,...i->...k", axes, delta)) - support_a - support_b
        gaps = np.where(norms > 1e-6, gaps, -np.inf)
        result = np.max(gaps, axis=(-3, -2, -1))
        for indices, plane_ids, box_ids in ((np.flatnonzero(self.planes[a]), a, b),
                                            (np.flatnonzero(self.planes[b]), b, a)):
            if not len(indices):
                continue
            p, box = plane_ids[indices], box_ids[indices]
            normal = first_rot[p, :, 2]
            offset = centers[box] - data.geom_xpos[p, None]
            height = np.einsum("gvi,gi->gv", offset, normal)
            support = np.sum(np.abs(np.einsum("gvij,gi->gvj", rotations[box], normal)) * self.halves[box], -1)
            result[indices] = np.max(height - support, -1)
        return self.refine_clearances(data, result)

    def refine_clearances(self, data, gaps):
        if self.refinement is not None:
            gaps = self.refinement.apply_native(data, gaps)
        if self.mesh_box_refinement is not None:
            gaps = self.mesh_box_refinement.apply_native(data, gaps)
        return gaps


def plane_clearance(center, rotation, half, point, normal):
    """Box clearance above a plane with unit upward/outward normal."""
    height = jnp.sum((center - point) * normal, axis=-1)
    support = jnp.sum(jnp.abs(jnp.einsum("...ij,...i->...j", rotation, normal,
                                        precision="highest")) * half, axis=-1)
    return height - support


def box_clearance(center_a, rotation_a, half_a, center_b, rotation_b, half_b):
    """Max normalized SAT gap over 15 axes; rotation columns are box axes."""
    # Work in A's coordinates. Avoid constructing/projection of 15 world axes.
    relative = jnp.matmul(jnp.swapaxes(rotation_a, -1, -2), rotation_b, precision="highest")
    absolute = jnp.abs(relative)
    delta = jnp.einsum("...ji,...j->...i", rotation_a, center_b - center_a, precision="highest")
    gap_a = jnp.abs(delta) - half_a - jnp.sum(absolute * half_b[..., None, :], axis=-1)
    delta_b = jnp.einsum("...ij,...i->...j", relative, delta, precision="highest")
    gap_b = jnp.abs(delta_b) - half_b - jnp.sum(absolute * half_a[..., :, None], axis=-2)
    next_axis, last_axis = jnp.array([1, 2, 0]), jnp.array([2, 0, 1])
    # Nine Ai x Bj axes, in a (3, 3) grid. Cross lengths use sums of squares,
    # avoiding cancellation in sqrt(1 - Cij**2) near parallel axes.
    projected = jnp.abs(delta[..., last_axis, None] * relative[..., next_axis, :]
                        - delta[..., next_axis, None] * relative[..., last_axis, :])
    radius_a = half_a[..., next_axis, None] * absolute[..., last_axis, :]
    radius_a += half_a[..., last_axis, None] * absolute[..., next_axis, :]
    radius_b = half_b[..., None, next_axis] * absolute[..., :, last_axis]
    radius_b += half_b[..., None, last_axis] * absolute[..., :, next_axis]
    length = jnp.sqrt(jnp.maximum(relative[..., next_axis, :] ** 2 + relative[..., last_axis, :] ** 2, 1e-20))
    gap_cross = jnp.where(length > 1e-6, (projected - radius_a - radius_b) / length, -jnp.inf)
    return jnp.maximum(jnp.maximum(jnp.max(gap_a, axis=-1), jnp.max(gap_b, axis=-1)),
                       jnp.max(gap_cross, axis=(-2, -1)))


class CollisionModel:
    def __init__(self, model, margin=.005, chunk_size=512, obstacle_names=(), obstacle_growth="xyz",
                 mesh_refinement_pairs=(), world_refinement_meshes=(), convex_face_max_axes=16,
                 finger_table_margin=None):
        import mujoco

        if model.npair:
            raise ValueError("Explicit MuJoCo contact-pair overrides are not supported")
        if not np.isfinite(margin) or margin < 0:
            raise ValueError("margin must be finite and nonnegative")
        self.margin = float(margin)
        if obstacle_growth not in ("xyz", "xy"):
            raise ValueError("Obstacle growth must be 'xyz' or 'xy'")
        self.obstacle_growth = obstacle_growth
        if not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        self.chunk_size = chunk_size
        self.kinematics = PandaKinematics(model)
        frames = {bid: i for i, bid in enumerate(self.kinematics.body_ids)}
        self.geom_ids = [g for g in range(model.ngeom) if model.geom_bodyid[g] in frames
                         and (model.geom_contype[g] or model.geom_conaffinity[g])]
        self.frame_indices, centers, rotations, sizes = [], [], [], []
        for gid in self.geom_ids:
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, model.geom_quat[gid])
            rotation = rotation.reshape(3, 3)
            if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[gid]
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                vertices = model.mesh_vert[start:start + count].astype(np.float64)
                low, high = vertices.min(axis=0), vertices.max(axis=0)
                center = (high + low) / 2
                half = (high - low) / 2
            elif model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
                center, half = np.zeros(3), model.geom_size[gid].copy()
            else:
                raise ValueError(f"Unsupported robot collision geom {gid}; envelope not defined")
            self.frame_indices.append(frames[int(model.geom_bodyid[gid])])
            center_body = model.geom_pos[gid] + rotation @ center
            if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
                body_vertices = vertices @ rotation.T + model.geom_pos[gid]
                body_low, body_high = body_vertices.min(axis=0), body_vertices.max(axis=0)
                # Intersect two enclosing boxes: compiled mesh axes and body axes.
                # Each individually contains the full mesh convex hull.
                centers.append([center_body, (body_low + body_high) / 2])
                rotations.append([rotation, np.eye(3)])
                sizes.append([half + 1e-6, (body_high - body_low) / 2 + 1e-6])
            else:
                centers.append([center_body, center_body])
                rotations.append([rotation, rotation])
                sizes.append([half + 1e-6, half + 1e-6])
        self.local_centers = np.asarray(centers)
        self.local_rotations = np.asarray(rotations)
        self.half_sizes = np.asarray(sizes)
        self.self_pairs = []
        exclusions = {int(value) for value in model.exclude_signature}

        def affinity(a, b):
            return ((model.geom_contype[a] & model.geom_conaffinity[b])
                    or (model.geom_contype[b] & model.geom_conaffinity[a]))

        for a, ga in enumerate(self.geom_ids):
            for b in range(a + 1, len(self.geom_ids)):
                gb = self.geom_ids[b]
                ba, bb = int(model.geom_bodyid[ga]), int(model.geom_bodyid[gb])
                wa, wb = int(model.body_weldid[ba]), int(model.body_weldid[bb])
                signature = (min(ba, bb) << 16) + max(ba, bb)
                if not affinity(ga, gb) or wa == wb or signature in exclusions:
                    continue
                parent_a = int(model.body_weldid[model.body_parentid[wa]])
                parent_b = int(model.body_weldid[model.body_parentid[wb]])
                filter_parent = not (model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
                if filter_parent and ((wb != 0 and parent_a == wb) or (wa != 0 and parent_b == wa)):
                    continue
                self.self_pairs.append((a, b))
        self.self_pairs = np.asarray(self.self_pairs, dtype=int).reshape(-1, 2)
        global_self_pairs = [(self.geom_ids[a], self.geom_ids[b]) for a, b in self.self_pairs]
        self.mesh_refinement = (ConvexFaceRefinement(model, global_self_pairs, mesh_refinement_pairs,
                                                   max_axes=convex_face_max_axes)
                                if mesh_refinement_pairs else None)
        self.world_pairs, self.world_geom_ids = [], []
        self.world_centers, self.world_rotations, self.world_sizes, self.world_is_plane = [], [], [], []
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        for gid in range(model.ngeom):
            if model.geom_bodyid[gid] in frames or not (model.geom_contype[gid] or model.geom_conaffinity[gid]):
                continue
            if model.body_weldid[model.geom_bodyid[gid]] != 0:
                raise ValueError("Moving obstacles are not supported; rebuild the model for static geometry")
            if model.geom_type[gid] not in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_PLANE):
                raise ValueError(f"Unsupported world collision geom {gid}")
            index = len(self.world_geom_ids)
            self.world_geom_ids.append(gid)
            self.world_centers.append(data.geom_xpos[gid].copy())
            self.world_rotations.append(data.geom_xmat[gid].reshape(3, 3).copy())
            self.world_sizes.append(model.geom_size[gid].copy())
            self.world_is_plane.append(model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE)
            for a, ga in enumerate(self.geom_ids):
                ba, bb = int(model.geom_bodyid[ga]), int(model.geom_bodyid[gid])
                signature = (min(ba, bb) << 16) + max(ba, bb)
                if model.body_weldid[ba] != 0 and affinity(ga, gid) and signature not in exclusions:
                    self.world_pairs.append((a, index))
        self.world_pairs = np.asarray(self.world_pairs, dtype=int).reshape(-1, 2)
        global_world_pairs = [(self.geom_ids[a], self.world_geom_ids[b]) for a, b in self.world_pairs]
        self.world_pair_margins = np.full(len(global_world_pairs), self.margin)
        if finger_table_margin is not None:
            if not np.isfinite(finger_table_margin) or finger_table_margin < 0:
                raise ValueError("Invalid finger/table margin")
            finger_bodies = {model.body(n).id for n in ("left_finger", "right_finger")}
            for i, (a, b) in enumerate(global_world_pairs):
                if model.geom(b).name == "table" and model.geom_bodyid[a] in finger_bodies:
                    self.world_pair_margins[i] = finger_table_margin
        self.world_refinement = (ConvexFaceRefinement(model, global_world_pairs, (),
                                  max_axes=convex_face_max_axes,
                                 world_mesh_names=world_refinement_meshes)
                                 if world_refinement_meshes else None)
        for name in ("world_centers", "world_rotations", "world_sizes", "world_is_plane"):
            setattr(self, name, np.asarray(getattr(self, name)))
        self.scalable_world = np.asarray([model.geom(g).name in obstacle_names for g in self.world_geom_ids])
        self.pair_geom_ids = ([tuple(sorted((self.geom_ids[a], self.geom_ids[b]))) for a, b in self.self_pairs]
                              + [tuple(sorted((self.geom_ids[a], self.world_geom_ids[b]))) for a, b in self.world_pairs])

    def boxes(self, q, fingers=None):
        poses = self.kinematics.forward(q, fingers)
        dtype = poses.positions.dtype
        rotations = poses.rotations[..., self.frame_indices, :, :]
        centers = poses.positions[..., self.frame_indices, None, :] + jnp.einsum(
            "...gij,gvj->...gvi", rotations, jnp.asarray(self.local_centers, dtype=dtype), precision="highest")
        rotations = jnp.matmul(rotations[..., None, :, :], jnp.asarray(self.local_rotations, dtype=dtype), precision="highest")
        return centers, rotations

    def clearance(self, q, fingers=None, obstacle_scale=1.):
        """Clearances minus safety margin, with bounded intermediate batch memory."""
        q = jnp.asarray(q)
        if q.ndim < 1 or q.shape[-1] != 7:
            raise ValueError("q must have shape (..., 7)")
        q = q.astype(jnp.result_type(q.dtype, jnp.float32))
        fingers = jnp.asarray((.04, .04) if fingers is None else fingers, dtype=q.dtype)
        if fingers.ndim < 1 or fingers.shape[-1] != 2:
            raise ValueError("fingers must have shape (..., 2)")
        fingers = jnp.broadcast_to(fingers, q.shape[:-1] + (2,))
        scale = jnp.broadcast_to(jnp.asarray(obstacle_scale, q.dtype), q.shape[:-1])
        flat_q, flat_f = q.reshape(-1, 7), fingers.reshape(-1, 2)
        count = flat_q.shape[0]
        if count <= self.chunk_size:
            return self._clearance(q, fingers, scale)
        padding = (-count) % self.chunk_size
        padded_q = jnp.pad(flat_q, ((0, padding), (0, 0)), mode="edge")
        padded_f = jnp.pad(flat_f, ((0, padding), (0, 0)), mode="edge")
        padded_s = jnp.pad(scale.reshape(-1), (0, padding), mode="edge")
        results = jax.lax.map(lambda inputs: self._clearance(*inputs),
                              (padded_q.reshape(-1, self.chunk_size, 7), padded_f.reshape(-1, self.chunk_size, 2),
                               padded_s.reshape(-1, self.chunk_size)))
        return Clearances(*(leaf.reshape(-1, leaf.shape[-1])[:count].reshape(q.shape[:-1] + (leaf.shape[-1],))
                            for leaf in results))

    def _clearance(self, q, fingers, obstacle_scale=1.):
        centers, rotations = self.boxes(q, fingers)
        dtype = centers.dtype
        sizes = jnp.asarray(self.half_sizes, dtype=dtype)
        sa, sb = self.self_pairs.T
        self_clearance = box_clearance(centers[..., sa, :, None, :], rotations[..., sa, :, None, :, :], sizes[sa, :, None, :],
                                       centers[..., sb, None, :, :], rotations[..., sb, None, :, :, :], sizes[sb, None, :, :])
        self_clearance = jnp.max(self_clearance, axis=(-2, -1))
        if self.mesh_refinement is not None:
            for index, ga, gb in self.mesh_refinement.entries:
                a, b = self.geom_ids.index(ga), self.geom_ids.index(gb)
                ha, hb = self.mesh_refinement.geometry[ga], self.mesh_refinement.geometry[gb]
                lower = convex_face_clearance(centers[..., a, 0, :], rotations[..., a, 0, :, :],
                    ha["vertices"] - ha["center"], ha["axes"],
                    centers[..., b, 0, :], rotations[..., b, 0, :, :],
                    hb["vertices"] - hb["center"], hb["axes"])
                self_clearance = self_clearance.at[..., index].set(jnp.maximum(self_clearance[..., index], lower))
        a, b = self.world_pairs.T
        world_centers = jnp.asarray(self.world_centers, dtype=dtype)[b]
        world_rotations = jnp.asarray(self.world_rotations, dtype=dtype)[b]
        world_sizes = jnp.asarray(self.world_sizes, dtype=dtype)[b]
        selected = jnp.asarray(self.scalable_world)[b]
        scale = jnp.where(selected, jnp.asarray(obstacle_scale)[..., None], 1.)
        if self.obstacle_growth == "xyz":
            support = jnp.sum(jnp.abs(world_rotations[:, 2, :]) * world_sizes, axis=-1)
            world_centers = world_centers + jnp.stack((jnp.zeros_like(scale), jnp.zeros_like(scale), (scale - 1) * support), axis=-1)
            world_sizes = world_sizes * scale[..., None]
        else:
            # Desktop tasks must learn to go around full-height obstacles.
            # Grow local x/y extents only, retaining their vertical extent.
            factors = jnp.stack((scale, scale, jnp.ones_like(scale)), axis=-1)
            grown = world_sizes * factors
            vertical = jnp.abs(world_rotations[:, 2, :])
            shift = jnp.sum(vertical * (grown - world_sizes), axis=-1)
            world_centers = world_centers + jnp.stack((jnp.zeros_like(shift), jnp.zeros_like(shift), shift), axis=-1)
            world_sizes = grown
        box = box_clearance(centers[..., a, :, :], rotations[..., a, :, :, :], sizes[a],
                            world_centers[..., None, :], world_rotations[:, None, :, :], world_sizes[..., None, :])
        normal = world_rotations[..., :, 2]
        plane = plane_clearance(centers[..., a, :, :], rotations[..., a, :, :, :], sizes[a],
                                world_centers[..., None, :], normal[:, None, :])
        world = jnp.max(jnp.where(jnp.asarray(self.world_is_plane)[b, None], plane, box), axis=-1)
        if self.world_refinement is not None:
            for index, ga, _ in self.world_refinement.entries:
                robot, _ = self.world_pairs[index]
                hull = self.world_refinement.geometry[ga]
                signs = jnp.asarray([[-1., -1., -1.], [-1., -1., 1.], [-1., 1., -1.], [-1., 1., 1.],
                                     [1., -1., -1.], [1., -1., 1.], [1., 1., -1.], [1., 1., 1.]], dtype)
                vertices = signs * world_sizes[..., index, None, :]
                # World boxes can grow in offline geometry curricula. Their
                # support must use the current size/center, never the final box.
                lower = convex_face_clearance(centers[..., robot, 0, :], rotations[..., robot, 0, :, :],
                    hull["vertices"] - hull["center"], hull["axes"],
                    world_centers[..., index, :], world_rotations[index], vertices, jnp.eye(3, dtype=dtype))
                world = world.at[..., index].set(jnp.maximum(world[..., index], lower))
        world = jnp.where(selected & (jnp.asarray(obstacle_scale)[..., None] == 0), jnp.inf, world)
        return Clearances(world - jnp.asarray(self.world_pair_margins, dtype=dtype), self_clearance - self.margin)
