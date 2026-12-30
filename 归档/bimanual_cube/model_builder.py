"""Build a pure-contact scene from the official left and right ROHand URDFs."""

from __future__ import annotations

import copy
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_ROOT = PROJECT_ROOT.parent / "1.1_drop_catch" / "third_party" / "rohand_urdf_ros2"
FINGER_PREFIXES = ("if", "mf", "rf", "lf")
def _official_assets(side: str) -> dict[str, bytes]:
    short = "l" if side == "left" else "r"
    return {path.name: path.read_bytes() for path in (OFFICIAL_ROOT / f"meshes_{short}").glob("*.STL")}


def _canonical_hand(side: str) -> ET.Element:
    urdf_path = OFFICIAL_ROOT / "urdf" / f"rohand_{side}.urdf"
    if not urdf_path.is_file():
        raise FileNotFoundError(urdf_path)
    short = "l" if side == "left" else "r"
    urdf = urdf_path.read_text(encoding="utf-8").replace(
        f"package://rohand_urdf_ros2/meshes_{short}/", ""
    )
    model = mujoco.MjModel.from_xml_string(urdf, assets=_official_assets(side))
    with tempfile.TemporaryDirectory() as tmpdir:
        xml_path = str(Path(tmpdir) / "hand.xml")
        mujoco.mj_saveLastXML(xml_path, model)
        return ET.parse(xml_path).getroot()


def _body(root: ET.Element, name: str) -> ET.Element:
    result = root.find(f".//body[@name='{name}']")
    if result is None:
        raise KeyError(name)
    return result


def _capsule(body: ET.Element, name: str, length: float, radius: float) -> None:
    # Collision proxies are deliberately invisible.  They are ordinary rigid
    # collision geometry, not another hand, adhesion, or a kinematic fixture.
    body.append(ET.Element("geom", {
        "name": name, "type": "capsule", "fromto": f"0 0 0 {-length} 0 0",
        "size": str(radius), "rgba": "0 0 0 0", "group": "3",
        "contype": "1", "conaffinity": "2", "friction": "1.30 0.01 0.001",
        "solref": "0.001 1", "solimp": "0.98 0.999 0.0002", "density": "120",
    }))


def _style_hand(root: ET.Element) -> None:
    """Render only the official hand meshes; keep collision proxies hidden."""
    for geom in root.findall(".//geom[@type='mesh']"):
        geom.attrib.pop("name", None)
        geom.set("contype", "0")
        geom.set("conaffinity", "0")
        geom.set("group", "2")
        geom.set("rgba", "0.72 0.76 0.82 1")
    for finger in FINGER_PREFIXES:
        _capsule(_body(root, f"{finger}_proximal_link"), f"{finger}_proximal_collision", .035, .008)
        distal = _body(root, f"{finger}_distal_link")
        _capsule(distal, f"{finger}_distal_collision", .038, .009)
        distal.append(ET.Element("geom", {
            "name": f"{finger}_tip_collision", "type": "sphere", "pos": "-0.038 0 0",
            "size": "0.011", "rgba": "0 0 0 0", "group": "3", "contype": "1",
            "conaffinity": "2", "friction": "1.30 0.01 0.001", "density": "120",
        }))
    _capsule(_body(root, "th_proximal_link"), "th_proximal_collision", .045, .010)
    distal = _body(root, "th_distal_link")
    _capsule(distal, "th_distal_collision", .040, .011)
    distal.append(ET.Element("geom", {
        "name": "th_tip_collision", "type": "sphere", "pos": "-0.040 0 0",
        "size": "0.013", "rgba": "0 0 0 0", "group": "3", "contype": "1",
        "conaffinity": "2", "friction": "1.30 0.01 0.001", "density": "120",
    }))


def _prefix_hand(root: ET.Element, side: str) -> tuple[list[ET.Element], list[ET.Element]]:
    prefix = f"{side}_"
    _style_hand(root)
    asset = root.find("asset")
    worldbody = root.find("worldbody")
    assert asset is not None and worldbody is not None
    for mesh in asset.findall("mesh"):
        mesh.set("name", prefix + str(mesh.get("name")))
        mesh.set("file", prefix + str(mesh.get("file")))
    for element in worldbody.iter():
        if element.get("name"):
            element.set("name", prefix + str(element.get("name")))
        if element.get("mesh"):
            element.set("mesh", prefix + str(element.get("mesh")))
    return [copy.deepcopy(x) for x in list(asset)], [copy.deepcopy(x) for x in list(worldbody)]


FACE_SPECS = (
    ("red", "0.0227 0 0", "0.0002 0.0218 0.0218", "1 .05 .04 1"),
    ("orange", "-0.0227 0 0", "0.0002 0.0218 0.0218", ".85 .10 .005 1"),
    ("green", "0 0.0227 0", "0.0218 0.0002 0.0218", ".03 .78 .18 1"),
    ("blue", "0 -0.0227 0", "0.0218 0.0002 0.0218", ".04 .25 1 1"),
    ("white", "0 0 0.0227", "0.0218 0.0218 0.0002", ".95 .95 .95 1"),
    ("yellow", "0 0 -0.0227", "0.0218 0.0218 0.0002", ".85 .68 .01 1"),
)


def _cube() -> ET.Element:
    body = ET.Element("body", {"name": "colour_cube", "pos": "0 0 .60"})
    body.append(ET.Element("freejoint", {"name": "colour_cube_joint"}))
    body.append(ET.Element("geom", {
        "name": "colour_cube_collision", "type": "box", "size": ".0225 .0225 .0225",
        "density": "1050", "friction": "1.20 .008 .0008", "rgba": ".08 .08 .09 1",
        "contype": "2", "conaffinity": "1", "solref": ".001 1", "solimp": ".98 .999 .0002",
    }))
    for colour, pos, size, rgba in FACE_SPECS:
        body.append(ET.Element("geom", {"name": f"face_{colour}", "type": "box", "pos": pos,
            "size": size, "rgba": rgba, "mass": "0", "contype": "0", "conaffinity": "0", "group": "2"}))
    return body


def build_model() -> tuple[mujoco.MjModel, dict[str, bytes]]:
    left = _canonical_hand("left")
    right = _canonical_hand("right")
    left_assets, left_world = _prefix_hand(left, "left")
    right_assets, right_world = _prefix_hand(right, "right")

    root = ET.Element("mujoco", {"model": "oymotion_bimanual_cube"})
    ET.SubElement(root, "compiler", {"angle": "radian", "autolimits": "true"})
    ET.SubElement(root, "option", {"timestep": ".0005", "gravity": "0 0 -9.81",
        "integrator": "implicitfast", "solver": "Newton", "iterations": "80", "cone": "elliptic"})
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "quality", {"shadowsize": "4096", "offsamples": "4"})
    ET.SubElement(visual, "headlight", {"ambient": ".18 .20 .28", "diffuse": ".45 .48 .55"})
    ET.SubElement(visual, "map", {"znear": ".01", "zfar": "8"})
    asset = ET.SubElement(root, "asset")
    asset.extend(left_assets + right_assets)
    world = ET.SubElement(root, "worldbody")

    mounts = (
        ("left", "0 -.053 .60", "1.5707963 0 0", left_world),
        ("right", "0 .053 .60", "-1.5707963 0 0", right_world),
    )
    for side, pos, euler, children in mounts:
        mount = ET.SubElement(world, "body", {"name": f"{side}_mount", "pos": pos, "euler": euler})
        mount.extend(children)
        mount.append(ET.Element("geom", {"name": f"{side}_palm_collision", "type": "box",
            "pos": "-.067 0 .003", "size": ".065 .041 .012", "rgba": "0 0 0 0", "group": "3",
            "friction": "1.20 .01 .001", "contype": "1", "conaffinity": "2", "density": "200"}))

    world.append(_cube())
    ET.SubElement(world, "camera", {"name": "camera_environment", "mode": "fixed",
        "pos": "-.05 0 1.20", "xyaxes": "1 0 0 0 1 0", "fovy": "38"})
    ET.SubElement(world, "light", {"pos": "-.2 -.4 1.4", "dir": ".1 .2 -1", "diffuse": ".75 .75 .75"})
    ET.SubElement(world, "geom", {"name": "floor", "type": "plane", "pos": "0 0 .15",
        "size": ".8 .8 .02", "rgba": ".035 .045 .07 1", "friction": ".9 .01 .001",
        "contype": "1", "conaffinity": "2"})
    ET.SubElement(world, "geom", {"name": "target_indicator", "type": "box", "pos": ".13 0 .60",
        "size": ".018 .018 .003", "rgba": "1 .05 .04 1", "contype": "0", "conaffinity": "0"})

    for joint in root.findall(".//joint"):
        joint.set("damping", ".035")
        joint.set("armature", ".00015")
        joint.set("frictionloss", ".002")
    actuator = ET.SubElement(root, "actuator")
    for joint in root.findall(".//joint"):
        name = joint.get("name")
        if not name:
            continue
        is_slide = joint.get("type") == "slide"
        attrs = {"name": f"act_{name}", "joint": name, "kp": "480" if is_slide else "7.5",
            "kv": "4" if is_slide else ".12", "forcelimited": "true",
            "forcerange": "-20 20" if is_slide else "-.30 .30",
            "ctrllimited": "true"}
        if name.endswith("th_root_link"):
            attrs["ctrlrange"] = "0 1.57"
        elif is_slide:
            attrs["ctrlrange"] = "0 .01" if name.endswith("th_slider_link") else "0 .019"
        else:
            attrs["ctrlrange"] = "-3.2 3.2"
        actuator.append(ET.Element("position", attrs))

    assets: dict[str, bytes] = {}
    for side in ("left", "right"):
        for filename, contents in _official_assets(side).items():
            assets[f"{side}_{filename}"] = contents
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=assets), assets
