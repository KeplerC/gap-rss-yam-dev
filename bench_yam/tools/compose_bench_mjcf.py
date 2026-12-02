# SPDX-License-Identifier: Apache-2.0
"""Compose THIS bench's bimanual YAM twin: i2rt YAM v1 + crank_4310, bases where the calibration put them.

RoboSimStudio's ``yam_i2rt`` twin is the older i2rt YAM with linear_4310 hands at a
620 mm base spacing -- the athena3 bench. This rig differs on all three counts, and
each one moves the tool:

* **Arm model.** The calibration here (hand-eye solves, the right arm's fitted
  joint offsets) was done against i2rt's ``arm/yam/v1`` model. Its FK disagrees
  with the twin's older model by up to 8 mm at the gripper over random postures.
* **Hand.** The rig carries ``crank_4310`` grippers, whose grasp site stands
  44.6 mm off the wrist axis (linear: on axis). Planning on the linear hand puts
  the real fingertips ~4.5 cm from every target.
* **Base spacing.** ``T_leftbase_rightbase``: 614.4 mm apart with a 1.9 deg relative
  rotation since the arms were remounted (recalibrated 2026-11-01); 400.8 mm before.
* **Joint ranges.** Narrowed to :data:`PLANNING_LIMITS`, inside what i2rt's driver
  clamps commands to, so the planners cannot plan a posture the real arm would
  be stopped short of.

So the arm+hand tree is taken from i2rt's own ``combine_arm_and_gripper_xml(YAM,
CRANK_4310)`` -- the exact model the calibration's FK used -- rather than re-derived.
What is added on top is what the twin composer (RoboSimStudio
``tools/compose_yam_i2rt.py``) adds, for the same reasons: actuator physics and
position actuators, both fingers actuated with the equality dropped (Newton imports
it with inverted polarity), ``gravcomp`` on every body, and ``right_``/``left_``
prefixes. ``<frame>`` elements are flattened into their children, because the
twin's importer is only exercised on frame-free files.

Base placement: right base at (0, -0.31, 0) -- where the twin's tasks expect the
work arm -- and the left base at ``inv(T_leftbase_rightbase)`` from it, the whole
transform, as grasp-anything-agent uses it. (Until 2026-11-01 only its y was used;
the remount's rotation is 4.6 sigma, and zeroing x/z in the left frame while keeping
it would put unmeasured offsets in the right one.) Re-run this after every
recalibration of the bases.

Run in an interpreter that has i2rt (yam-bimanual-calib's ``.venv``)::

    ~/bosch-crate/yam-bimanual-calib/.venv/bin/python tools/compose_bench_mjcf.py
"""

from __future__ import annotations

import argparse
import copy
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

# Same constants as RoboSimStudio tools/compose_yam_i2rt.py (newton_tasks' yam_asset.py).
I_ROTOR = 1.2e-5
B_ROTOR = 2.0e-5
GEAR = [40.0, 40.0, 40.0, 10.0, 10.0, 10.0]
PEAK_TORQUE = [27.0, 27.0, 27.0, 10.0, 10.0, 10.0]
FRICTIONLOSS = [0.12, 0.12, 0.12, 0.04, 0.04, 0.04]
FINGER_ARMATURE = 0.05
FINGER_DAMPING = 2.0
FINGER_FRICTIONLOSS = 0.5
FINGER_FORCE = 80.0

RIGHT_BASE = np.array([0.0, -0.31, 0.0])


def _quat(text: str | None) -> np.ndarray:
    return np.array([float(v) for v in text.split()]) if text else np.array([1.0, 0.0, 0.0, 0.0])


def _vec(text: str | None) -> np.ndarray:
    return np.array([float(v) for v in text.split()]) if text else np.zeros(3)


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _qrot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    p = np.array([0.0, *v])
    qc = q * np.array([1.0, -1.0, -1.0, -1.0])
    return _qmul(_qmul(q, p), qc)[1:]


def _fmt(values) -> str:
    return " ".join(f"{float(v):.10g}" for v in values)


def flatten_frames(parent: ET.Element) -> None:
    """Fold every ``<frame pos quat>`` into its children's own pos/quat, recursively."""
    for child in list(parent):
        flatten_frames(child)
    for index, frame in enumerate(list(parent)):
        if frame.tag != "frame":
            continue
        fpos, fquat = _vec(frame.get("pos")), _quat(frame.get("quat"))
        if frame.get("euler") or frame.get("axisangle") or frame.get("xyaxes") or frame.get("zaxis"):
            raise ValueError("only pos/quat frames are handled")
        at = list(parent).index(frame)
        parent.remove(frame)
        for offset, child in enumerate(list(frame)):
            if child.get("fromto"):
                raise ValueError(f"fromto under a frame is not handled ({child.tag})")
            pos, quat = _vec(child.get("pos")), _quat(child.get("quat"))
            child.set("pos", _fmt(fpos + _qrot(fquat, pos)))
            child.set("quat", _fmt(_qmul(fquat, quat)))
            parent.insert(at + offset, child)


PLANNING_LIMITS = [(-2.09, 3.14), (0.0, 3.14), (0.05, 3.14), (-1.693, 1.35), (-1.50, 1.50), (-2.00, 2.00)]
"""Joint ranges the twin plans inside [rad], tighter than i2rt's own.

i2rt's driver clamps commands at its model's ranges widened by 0.15 rad; planning
inside these instead keeps every plan short of where the arm would be clamped,
with margin. They are the ranges the stock controllers robot configs carried (j4's
lower bound relaxed to the URDF's -1.693, per yam-bimanual-calib robot_configs/README).
A tilted wipe planned wrist roll 5.4 deg past j6's +-2.0 against the model's wider
range before these were applied."""


def driver_limits(side: str) -> list[tuple[float, float]]:
    del side
    return list(PLANNING_LIMITS)


def _quat_from_matrix(R: np.ndarray) -> np.ndarray:
    """(w, x, y, z) of a proper rotation matrix."""
    w = np.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
    x = np.copysign(np.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2.0, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2.0, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2.0, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def left_base_pose(sep: dict) -> tuple[np.ndarray, np.ndarray, str]:
    """The left base's position and (w, x, y, z) in the twin's world, from ``T_leftbase_rightbase``.

    ``T_lr`` maps right-base points into the left base frame, so the left base is
    ``inv(T_lr)`` from the right base, whose axes are the world's. The whole
    transform is used, as grasp-anything-agent uses it; the file's significance
    block is reported, not applied.
    """
    T_lr = np.asarray(sep["matrix"], dtype=np.float64)
    U, _, Vt = np.linalg.svd(T_lr[:3, :3])
    R_rl = (U @ Vt).T
    sig = sep["metadata"]["uncertainty"]["significance_sigma"]
    note = ", ".join(f"{k} {float(v):.2f} sigma" for k, v in sig.items())
    return RIGHT_BASE + (-R_rl @ T_lr[:3, 3]), _quat_from_matrix(R_rl), note


def compose_arm(
    combined: ET.Element,
    side: str,
    base_pos: np.ndarray,
    limits: list[tuple[float, float]] | None = None,
    base_quat: np.ndarray | None = None,
) -> ET.Element:
    base = copy.deepcopy(combined.find("worldbody").find("body"))
    if base.get("name") != "base":
        raise ValueError("combined model's root body is not 'base'")
    flatten_frames(base)
    joints = {j.get("name"): j for j in base.iter("joint")}
    for i in range(1, 7):
        j = joints[f"joint{i}"]
        # The model's range, narrowed to what the driver clamps commands into:
        # the planners must never produce a posture the arm would be stopped
        # short of (a tilted wipe planned wrist roll 5.4 deg past the driver's
        # j6 limit against i2rt's wider model range).
        if limits is not None:
            lo, hi = (float(v) for v in j.get("range").split())
            dlo, dhi = limits[i - 1]
            j.set("range", f"{max(lo, dlo):.6g} {min(hi, dhi):.6g}")
            j.set("limited", "true")
        j.set("armature", f"{GEAR[i - 1] ** 2 * I_ROTOR:.6g}")
        j.set("damping", f"{GEAR[i - 1] ** 2 * B_ROTOR:.6g}")
        j.set("frictionloss", f"{FRICTIONLOSS[i - 1]:.6g}")
        j.set("actuatorfrcrange", f"{-PEAK_TORQUE[i - 1]:g} {PEAK_TORQUE[i - 1]:g}")
    for name in ("joint7", "joint8"):
        j = joints[name]
        j.set("armature", f"{FINGER_ARMATURE:g}")
        j.set("damping", f"{FINGER_DAMPING:g}")
        j.set("frictionloss", f"{FINGER_FRICTIONLOSS:g}")
        j.set("actuatorfrcrange", f"{-FINGER_FORCE:g} {FINGER_FORCE:g}")
    for body in base.iter("body"):
        body.set("name", f"{side}_{body.get('name')}")
        body.set("gravcomp", "1")
    for tag in ("joint", "site"):
        for node in base.iter(tag):
            if node.get("name"):
                node.set("name", f"{side}_{node.get('name')}")
    base.set("pos", _fmt(base_pos))
    base.set("quat", "1 0 0 0" if base_quat is None else _fmt(base_quat))
    return base


def main() -> int:
    here = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calib-repo", default=str(Path.home() / "bosch-crate/yam-bimanual-calib"))
    parser.add_argument("--out", default=str(here / "assets/yam_crank_bench"))
    args = parser.parse_args()

    from i2rt.robots.utils import ArmType, GripperType, combine_arm_and_gripper_xml  # noqa: PLC0415

    source = Path(combine_arm_and_gripper_xml(ArmType.YAM, GripperType.CRANK_4310))
    combined = ET.parse(source).getroot()
    finger_range = float(combined.find(".//joint[@name='joint7']").get("range").split()[1])

    sep = yaml.safe_load((Path(args.calib_repo) / "extrinsics/T_leftbase_rightbase.yaml").read_text())
    left_base, left_quat, note = left_base_pose(sep)
    print(f"[compose] T_leftbase_rightbase composed {sep['metadata'].get('composed_at')}: {note}")

    out = Path(args.out)
    (out / "assets").mkdir(parents=True, exist_ok=True)
    root = ET.Element("mujoco", {"model": "yam_crank_bench"})
    ET.SubElement(root, "compiler", {"angle": "radian", "meshdir": "assets"})
    asset = ET.SubElement(root, "asset")
    for mesh in combined.find("asset").iter("mesh"):
        src = Path(mesh.get("file"))
        shutil.copy2(src, out / "assets" / src.name)
        attrs = {k: v for k, v in mesh.attrib.items() if k != "file"}
        attrs["file"] = src.name
        ET.SubElement(asset, "mesh", attrs)

    world = ET.SubElement(root, "worldbody")
    contact = ET.Element("contact")
    actuator = ET.Element("actuator")
    for side, base_pos, base_quat in (("right", RIGHT_BASE, np.array([1.0, 0, 0, 0])), ("left", left_base, left_quat)):
        limits = driver_limits(side)
        world.append(compose_arm(combined, side, base_pos, limits, base_quat))
        print(f"[compose] {side}: joint ranges narrowed to the planning limits: {limits}")
        for a, b in (("gripper", "tip_left"), ("gripper", "tip_right"), ("tip_left", "tip_right")):
            ET.SubElement(contact, "exclude", {"body1": f"{side}_{a}", "body2": f"{side}_{b}"})
        for i in range(1, 7):
            ET.SubElement(actuator, "position", {
                "name": f"act_{side}_joint{i}", "joint": f"{side}_joint{i}", "kp": "300", "kv": "30",
                "forcerange": f"{-PEAK_TORQUE[i - 1]:g} {PEAK_TORQUE[i - 1]:g}",
            })
        for finger in ("joint7", "joint8"):
            ET.SubElement(actuator, "position", {
                "name": f"act_{side}_{finger}", "joint": f"{side}_{finger}", "kp": "600", "kv": "20",
                "ctrlrange": f"0 {finger_range:g}", "forcerange": f"{-FINGER_FORCE:g} {FINGER_FORCE:g}",
            })
    root.append(contact)
    root.append(actuator)
    ET.indent(root)
    text = ET.tostring(root, encoding="unicode") + "\n"
    if re.search(r"<frame\b", text):
        raise RuntimeError("a <frame> survived flattening")
    (out / "yam_crank_bench_arms.xml").write_text(text)
    print(f"[compose] {out / 'yam_crank_bench_arms.xml'}: right base {RIGHT_BASE}, left base {left_base} "
          f"quat {np.round(left_quat, 6)}, "
          f"finger travel {finger_range * 1000:.1f} mm each, from {source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
