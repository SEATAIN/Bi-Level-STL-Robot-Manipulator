"""Compose tabletop scenes while preserving the upstream Panda asset files."""
import json
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent


def vec(values):
    return " ".join(str(float(v)) for v in values)


def gripper_servo_scale(config):
    """Static simulation jaw-PD scale; force limits and geometry stay native."""
    value = config.get("manipulation_runtime", {}).get("gripper_servo_gain_scale", 1.)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
        raise ValueError("Gripper servo gain scale must be a finite positive number")
    return float(value)


def load_config(path, _parents=()):
    path = Path(path).resolve()
    if path in _parents:
        raise ValueError("Circular scene configuration inheritance")
    config = json.loads(path.read_text())
    parent = config.pop("extends", None)
    if parent is None:
        return config
    base = load_config(path.parent / parent, _parents + (path,))
    def merge(left, right):
        result = dict(left)
        for key, value in right.items():
            result[key] = merge(result[key], value) if isinstance(result.get(key), dict) and isinstance(value, dict) else value
        return result
    return merge(base, config)




def make_model(config):
    source = ROOT / "assets/panda/panda.xml"
    if not source.exists():
        raise FileNotFoundError("Panda assets missing: run python scripts/fetch_franka_assets.py")
    root = ET.parse(source).getroot()
    root.find("compiler").set("meshdir", str(source.parent / "assets"))
    root.find("option").set("timestep", str(config["physics_dt"]))
    root.find("option").set("gravity", "0 0 -9.81")
    hand = root.find(".//body[@name='hand']")
    ET.SubElement(hand, "site", name="tcp", pos="0 0 0.1034", size="0.009",
                  rgba="1 0.5 0 1", group="0")
    # TCP is the midpoint between open fingertips; it is a kinematic marker.
    world = root.find("worldbody")
    asset = root.find("asset")
    ET.SubElement(asset, "texture", name="floor_tex", type="2d", builtin="checker",
                  rgb1="0.19 0.22 0.27", rgb2="0.24 0.27 0.32", width="512", height="512")
    ET.SubElement(asset, "material", name="floor_mat", texture="floor_tex", texrepeat="4 4",
                  reflectance="0.1")
    ET.SubElement(world, "geom", name="floor", type="plane", pos="0 0 -0.78", size="3 3 .1",
                  material="floor_mat")
    table = config.get("table", {})
    ET.SubElement(world, "geom", name="table", type="box",
                  pos=vec(table.get("center", [.35, 0, -.04])),
                  size=vec(table.get("half_size", [.70, .65, .04])), rgba=".56 .42 .29 1")
    for x in table.get("leg_x", [-.23, .93]):
        for y in table.get("leg_y", [-.53, .53]):
            ET.SubElement(world, "geom", type="box", pos=vec([x, y, -.43]),
                          size=".035 .035 .35", rgba=".2 .23 .28 1")
    for obstacle in config["obstacles"]:
        if obstacle.get("shape", "box") != "box":
            raise ValueError("Only box obstacles and composites of boxes are supported")
        ET.SubElement(world, "geom", name=obstacle["name"], type="box",
                      pos=vec(obstacle["center"]), size=vec(obstacle["half_size"]),
                      euler=vec([0, 0, obstacle.get("yaw", 0)]),
                      rgba=vec(obstacle.get("rgba", [.78, .23, .19, 1])))
    ET.SubElement(world, "light", pos="1 -1 2.5", dir="-.3 .3 -1", diffuse=".7 .7 .7")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="960")
    ET.SubElement(visual, "headlight", ambient=".35 .35 .35", diffuse=".6 .6 .6")
    centers = np.asarray(config["target_centers"], dtype=float)
    if centers.ndim != 2 or centers.shape[1] != 3 or not 1 <= len(centers) <= 26 or not np.isfinite(centers).all():
        raise ValueError("Expected 1 to 26 finite 3D target centers")
    names = config.get("target_names", list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(centers)]))
    if len(names) != len(centers) or len(set(names)) != len(names):
        raise ValueError("Target names must be unique and match the number of centers")
    colors = [".15 .65 1 .27", ".2 .9 .45 .27", "1 .75 .1 .27"]
    for i, center in enumerate(centers):
        if config.get("task", {}).get("tcp_height") is not None:
            # Show target footprints painted on the tabletop for planar tasks.
            ET.SubElement(world, "site", name=f"target_{names[i]}", type="cylinder",
                          pos=vec([center[0], center[1], .002]), size=f"{config['target_radius']} .001",
                          rgba=colors[i % len(colors)], group="0")
        else:
            ET.SubElement(world, "site", name=f"target_{names[i]}", type="sphere",
                          pos=vec(center), size=str(config["target_radius"]), rgba=colors[i % len(colors)], group="0")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return model, np.asarray(centers)


def make_manipulation_model(config):
    """Native free-body payload; no attachment constraint or asset modification.

    Kept separate from make_model so frozen, robot-only experiments retain the
    same model dimensions and XML. The design preview and physical plant share
    precisely the same payload geometry, inertia, and finger actuators.
    """
    base, _ = make_model(config)
    with tempfile.TemporaryDirectory(prefix="franka-payload-") as temporary:
        path = Path(temporary) / "scene.xml"
        mujoco.mj_saveLastXML(str(path), base)
        tree = ET.parse(path)
    palette = [(0.78, .54, 0), (.14, .49, .70), (.15, .61, .45), (.54, .34, .69), (.33, .38, .43)]
    for name, color in zip(config["target_names"], palette):
        tree.find(f".//site[@name='target_{name}']").set("rgba", vec([*color, .45]))
    obj = config["manipulation"]["object"]
    contact = config.get("manipulation_runtime", {}).get("contact_solver", {})
    if contact:
        option = tree.getroot().find("option")
        option.set("cone", contact["cone"])
        option.set("impratio", str(contact["impratio"]))
    pickup = config["target_names"].index(config["manipulation"]["pickup"])
    body = ET.SubElement(tree.getroot().find("worldbody"), "body", name=obj["name"],
                         pos=vec(config["target_centers"][pickup]))
    ET.SubElement(body, "freejoint", name="payload_free")
    ET.SubElement(body, "geom", name="payload_box", type="box",
                  size=vec(np.asarray(obj["size"]) / 2), mass=str(obj["mass_kg"]),
                  friction=vec(obj["friction"]), rgba=vec(obj["rgba"]), condim="4")
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
    scale = gripper_servo_scale(config)
    model.actuator_gainprm[7] *= scale
    model.actuator_biasprm[7, 1:] *= scale
    return model
