"""Tool geometry and obstacle clearance primitives."""
import mujoco
import numpy as np

def _tool_geometry(model):
    """Local collision vertices of the open hand and both fingers."""
    body_ids = {model.body(name).id for name in ("hand", "left_finger", "right_finger")}
    vertices = []
    for gid in range(model.ngeom):
        if model.geom_bodyid[gid] not in body_ids or not (model.geom_contype[gid] or model.geom_conaffinity[gid]):
            continue
        if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[gid]
            first, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            local = model.mesh_vert[first:first + count].copy()
        elif model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
            local = np.array(np.meshgrid(*[[-h, h] for h in model.geom_size[gid]], indexing="ij")).reshape(3, -1).T
        else:
            raise ValueError("Unsupported tool shape for operating-area inspection")
        vertices.append((gid, local))
    if not vertices:
        raise ValueError("No hand/finger collision geometry found")
    return vertices

def _tool_edge_clearance(data, vertices, area):
    points = np.concatenate([local @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
                             for gid, local in vertices])[:, :2]
    low, high = np.asarray(area["xy_min"]), np.asarray(area["xy_max"])
    return float(np.min(np.r_[points.min(0) - low, high - points.max(0)]))
