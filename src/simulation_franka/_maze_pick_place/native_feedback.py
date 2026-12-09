"""Parallel native MuJoCo feedback, without changing physical integration.

The C bridge either inspects a state or advances each native mj_step and
mj_forward while retaining feedback at every physical substep. Its library
is built in /tmp, not among scene assets or experiment results.
"""
import ctypes
import fcntl
import hashlib
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

import mujoco
import numpy as np


def _library():
    source = Path(__file__).with_name("_native_feedback.c")
    package = Path(mujoco.__file__).parent
    native = package / ("libmujoco.so." + mujoco.__version__)
    compiler = shutil.which("gcc")
    if compiler is None or not native.is_file():
        raise RuntimeError("Batched native feedback requires gcc and the installed Linux MuJoCo shared library")
    digest = hashlib.sha256(source.read_bytes() + str(native).encode() + platform.machine().encode()).hexdigest()[:24]
    directory = Path(tempfile.gettempdir()) / "simulation_franka_native"
    directory.mkdir(exist_ok=True)
    target = directory / (digest + ".so")
    with (directory / (digest + ".lock")).open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            temporary = directory / (digest + ".tmp.so")
            subprocess.run([compiler, "-O3", "-shared", "-fPIC", "-fopenmp", "-I", str(package / "include"),
                str(source), str(native), "-lm", "-Wl,-rpath," + str(package), "-o", str(temporary)],
                check=True, capture_output=True, text=True)
            temporary.replace(target)
    return ctypes.CDLL(str(target))


class NativeFeedback:
    def __init__(self, model, datas, threads, site, body, payload, table, fingers, moving, margin, finger_table_margin=None):
        self.model, self.datas = model, list(datas)
        self.threads = min(threads, len(self.datas))
        self.addresses = np.asarray([data._address for data in self.datas], dtype=np.uintp)
        self.fingers = np.asarray(fingers, dtype=np.int32)
        self.moving = np.asarray(moving, dtype=np.int32)
        self.ids = site, body, payload, table
        self.margin = margin
        self.finger_table_margin = margin if finger_table_margin is None else finger_table_margin
        self.spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.size = mujoco.mj_stateSize(model, self.spec)
        self.output = np.empty((len(self.datas), model.nq + model.nv + 28), np.float64)
        self.library = _library()
        self.function = self.library.feedback_batch
        doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        integers = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        self.function.argtypes = [ctypes.c_void_p, np.ctypeslib.ndpointer(dtype=np.uintp, flags="C_CONTIGUOUS"),
            doubles, doubles, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, integers, integers, ctypes.c_double, ctypes.c_double, doubles]
        self.function.restype = None
        self.advance_function = self.library.advance_batch
        self.advance_function.argtypes = [ctypes.c_void_p,
            np.ctypeslib.ndpointer(dtype=np.uintp, flags="C_CONTIGUOUS"), doubles,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, integers, integers, ctypes.c_double, ctypes.c_double, doubles]
        self.advance_function.restype = None
        self.advance_output = None
        self.tool_plane_function = self.library.tool_plane_support
        self.tool_plane_function.argtypes = ([doubles] * 5 + [ctypes.c_int, ctypes.c_int]
            + [doubles] * 2 + [ctypes.c_double, ctypes.c_int, doubles])
        self.tool_plane_function.restype = None

    def forward(self, states, controls):
        states = np.ascontiguousarray(states, dtype=np.float64)
        controls = np.ascontiguousarray(controls, dtype=np.float64)
        if states.shape != (len(self.datas), self.size) or controls.shape != (len(self.datas), self.model.nu):
            raise ValueError("Native state/control batch dimensions differ from the allocated plant")
        self.function(self.model._address, self.addresses, states, controls, len(self.datas), self.size,
            int(self.spec), self.threads, *self.ids, self.fingers, self.moving, self.margin, self.finger_table_margin, self.output)
        # Consumers retain observations across steps, so never return views of
        # the reusable foreign output buffer.
        return self.output.copy()

    def advance(self, controls):
        """Advance real MuJoCo data and return all substep contact feedback."""
        controls = np.ascontiguousarray(controls, dtype=np.float64)
        if (controls.ndim != 3 or controls.shape[0] != len(self.datas)
                or controls.shape[1] < 1 or controls.shape[2] != self.model.nu):
            raise ValueError("Expected native controls with shape (worlds, substeps, actuators)")
        shape = controls.shape[:2] + (self.output.shape[-1],)
        if self.advance_output is None or self.advance_output.shape != shape:
            self.advance_output = np.empty(shape, np.float64)
        self.advance_function(self.model._address, self.addresses, controls,
            len(self.datas), controls.shape[1], self.threads, *self.ids,
            self.fingers, self.moving, self.margin, self.finger_table_margin, self.advance_output)
        return self.advance_output.copy()

    def tool_plane_clearance(self, tcp, rotations, openings, base, directions, area):
        """Exact hand/finger hull clearance at every supplied native pose."""
        tcp, rotations, openings, base, directions, low, high = (
            np.ascontiguousarray(v, dtype=np.float64)
            for v in (tcp, rotations, openings, base, directions, area['xy_min'], area['xy_max']))
        if tcp.ndim != 2 or tcp.shape[1:] != (3,) or base.ndim != 2 or base.shape[1:] != (3,):
            raise ValueError("Expected TCP and tool-point arrays with three coordinates")
        count, vertices = len(tcp), len(base)
        if (rotations.shape != (count, 3, 3) or openings.shape != (count, 2)
                or directions.shape != (vertices, 2, 3) or not vertices
                or low.shape != (2,) or high.shape != (2,) or np.any(low >= high)):
            raise ValueError("Native tool-plane support dimensions or table bounds differ")
        margin = area['tool_edge_margin']
        if (not np.isfinite(margin) or margin < 0
                or not all(np.isfinite(v).all() for v in (tcp, rotations, openings, base, directions, low, high))):
            raise ValueError("Native tool-plane support requires finite geometry and a nonnegative margin")
        output = np.empty(count, dtype=np.float64)
        if count:
            self.tool_plane_function(tcp, rotations, openings, base, directions,
                count, vertices, low, high, margin, min(self.threads, count), output)
        return output


    def advance_detailed(self, controls):
        """One native world, preserving all ordered substep contact records."""
        controls = np.ascontiguousarray(controls, dtype=np.float64)
        if (len(self.datas) != 1 or controls.ndim != 3 or controls.shape[0] != 1
                or controls.shape[1] < 1 or controls.shape[2] != self.model.nu):
            raise ValueError("Detailed serial feedback requires one native world")
        shape = controls.shape[:2] + (self.output.shape[-1],)
        if self.advance_output is None or self.advance_output.shape != shape:
            self.advance_output = np.empty(shape, np.float64)
        if not hasattr(self, "detailed_function"):
            doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
            integers = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
            self.detailed_function = self.library.advance_one_detailed
            self.detailed_function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, doubles,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                integers, integers, ctypes.c_double, ctypes.c_double, doubles, doubles, ctypes.c_int]
            self.detailed_function.restype = ctypes.c_int
        capacity = max(4096, controls.shape[1] * 4 * self.model.ngeom ** 2)
        if not hasattr(self, "detailed_contacts") or len(self.detailed_contacts) < capacity:
            self.detailed_contacts = np.empty((capacity, 4), np.float64)
        count = self.detailed_function(self.model._address, self.datas[0]._address, controls,
            controls.shape[1], *self.ids, self.fingers, self.moving, self.margin, self.finger_table_margin,
            self.advance_output, self.detailed_contacts, len(self.detailed_contacts))
        if count > len(self.detailed_contacts):
            raise RuntimeError("Detailed native contact buffer overflow; no records may be truncated")
        self.last_forbidden_contacts = []
        for _, a, b, distance in self.detailed_contacts[:count]:
            self.last_forbidden_contacts.append({
                "geoms": [self.model.geom(int(a)).name, self.model.geom(int(b)).name],
                "distance": float(distance), "physical_contact": bool(distance <= 0)})
        return self.advance_output.copy()

    def envelope_clearances(self, envelopes, data):
        """Double world-axis SAT; original NumPy transformations and bounds."""
        if envelopes.model is not self.model:
            raise ValueError("Native envelope model mismatch")
        m = self.model
        body_rot = data.xmat[m.geom_bodyid].reshape(-1, 3, 3)
        first_rot = data.geom_xmat.reshape(-1, 3, 3)
        rotations = np.stack((first_rot, body_rot @ envelopes.rotations[:, 1]), 1)
        first = data.geom_xpos + np.einsum("gij,gj->gi", first_rot, envelopes.centers[:, 0])
        second = data.xpos[m.geom_bodyid] + np.einsum("gij,gj->gi", body_rot, envelopes.centers[:, 1])
        centers = np.stack((first, second), 1)
        if not (np.isfinite(centers).all() and np.isfinite(rotations).all()):
            raise FloatingPointError("Envelope poses must be finite")
        if not hasattr(self, "envelope_function"):
            doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
            integers = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
            self.envelope_function = self.library.envelope_gaps
            self.envelope_function.argtypes = [ctypes.c_int, integers, integers] + [doubles] * 6
            self.envelope_function.restype = None
        pairs = np.ascontiguousarray(envelopes.pairs, dtype=np.int32)
        planes = np.ascontiguousarray(envelopes.planes, dtype=np.int32)
        output = np.empty(len(pairs), np.float64)
        self.envelope_function(len(pairs), pairs, planes,
            np.ascontiguousarray(centers), np.ascontiguousarray(rotations),
            np.ascontiguousarray(envelopes.halves), np.ascontiguousarray(data.geom_xpos),
            np.ascontiguousarray(first_rot), output)
        return envelopes.refine_clearances(data, output)
