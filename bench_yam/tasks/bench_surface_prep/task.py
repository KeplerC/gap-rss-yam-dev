# SPDX-License-Identifier: Apache-2.0
"""``surface_prep`` as the twin of THIS bench: crank hands, i2rt YAM v1, one wrist camera.

The real-robot path (RoboSimStudio ``tools/real_run.py``) runs a graph against the
task's own ``Env`` as a kinematic twin: every ``robot.*``/``motion.*`` tool plans on
the twin's arms and hands, and every camera frame is stamped with the twin's camera
pose. So the twin has to BE this bench, and ``surface_prep`` as shipped is the
athena3 bench. Three things are swapped here and nothing else:

* **embodiment** ``yam_crank_bench`` -- i2rt's YAM v1 + crank_4310, composed by
  ``tools/compose_bench_mjcf.py`` with the bases where ``T_leftbase_rightbase`` puts them
  (614.4 mm since the 2026-11-01 remount).
* **gripper** ``crank_4310_bench`` -- the crank hand's TCP, closing axis and jaw
  span, measured off that model (numbers and method below).
* **cameras** ``overhead`` -- the ZED-M, at its eye-to-hand solve
  (``T_rightbase_overhead.yaml``) -- and ``right_wrist`` -- the D405 on the right
  hand, at the 640x480 stream the real rig runs and the hand-eye extrinsic
  ``yam-bimanual-calib`` solved for it (``T_right_wrist_gripper_cam.yaml``, run_052,
  2026-10-14). A rig file that streams only one of them gets an observation with
  only that one.

The scene, layout, tools and goal are ``surface_prep/wipe_varied``'s. On hardware
the twin's own bar and sponge are never looked at -- the graph perceives the real
bench through the real camera -- so the sim layout only matters to ``--no-hardware``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from robosimstudio.core.cameras import CameraSpec
from robosimstudio.core.math import xform_from_matrix
from robosimstudio.robots.embodiments.yam_i2rt import YAM_I2RT
from robosimstudio.robots.registry import register_embodiment, register_gripper
from robosimstudio.specs import ArmSpec, AssetSpec, GripperSpec, TaskSuite
from robosimstudio_bench.taskbuild.registry import get_suite, register_suite

BENCH = Path(__file__).resolve().parents[2]
CALIB = Path.home() / "bosch-crate/yam-bimanual-calib"

FINGER_TRAVEL = 0.039574
"""Each crank finger's slide range in i2rt's model [m]. 0 is CLOSED (pads touching),
the top of the range is open -- measured off the pad faces, not the tip bodies,
whose origins move the other way."""

CRANK_4310_BENCH = register_gripper(
    GripperSpec(
        name="crank_4310_bench",
        finger_names=("{arm}_joint7", "{arm}_joint8"),
        finger_open_q=(FINGER_TRAVEL, FINGER_TRAVEL),
        finger_closed_q=(0.0, 0.0),
        open_width=FINGER_TRAVEL,
        # Inner pad faces 75.0 mm apart at full open in the model (gap = 2 q - 4.1 mm,
        # sampled at five q). The real hand's gap is the rig file's business.
        span=0.0750,
        tcp_body="{arm}_gripper",
        # i2rt's own grasp_site for the crank hand, in the gripper body, from
        # combine_arm_and_gripper_xml(YAM, CRANK_4310): on the pads' bottom edge
        # (the pad face runs x 25.3..50.7 mm, z -146.8..-131.5 mm), 44.6 mm off the
        # wrist axis. Grasps that want pad ON the object say so with a depth
        # (the sponge's grip_depth_m, the bar hold's pad_center_m).
        tcp_offset=(0.0445904, -0.0000883, -0.1467644),
        tcp_offset_rot=(1.0, 0.0, 0.0, 0.0),
        approach_axis=(0.0, 0.0, -1.0),
        # Fingers slide along the gripper body's y (joint7 -y, joint8 +y).
        close_axis=(0.0, -1.0, 0.0),
        finger_bodies=(("{arm}_tip_left",), ("{arm}_tip_right",)),
        tip_reach=0.035,
    )
)


def _arm(side: str) -> ArmSpec:
    return ArmSpec(
        name=side,
        joint_names=tuple(f"{side}_joint{i}" for i in range(1, 7)),
        gripper=CRANK_4310_BENCH.name,
        home_q=(0.0, 1.4, 1.2, 0.0, 1.1, 0.0),
    )


YAM_CRANK_BENCH = register_embodiment(
    replace(
        YAM_I2RT,
        name="yam_crank_bench",
        asset=AssetSpec(path=str(BENCH / "assets/yam_crank_bench/yam_crank_bench_arms.xml")),
        arms=(_arm("right"), _arm("left")),
        # The bases stand BELOW the mat on this bench. Measured 2026-10-21: the right
        # wrist camera's depth of the mat, through the bench FK and the hand-eye
        # extrinsic (orientation agreeing with the measured mat normal to 1.0 deg),
        # puts the mat surface 20.5 mm above the right base plane. surface_prep's
        # mat stands 10 mm on the 0.75 m bench top, so the bases go 10.5 mm under
        # the bench top to put the twin's mat where the real one is.
        base_offset=(-0.3475, 0.0, -0.0105, 0.0, 0.0, 0.0, 1.0),
    )
)


def _wrist_camera() -> CameraSpec:
    """The calibrated right-wrist D405, mounted on the right gripper (mount) body.

    ``T_right_wrist_gripper_cam`` is the camera in i2rt's ``gripper`` body -- the
    frame ``fk.frame: gripper`` names, which is ``right_gripper`` in the bench
    MJCF -- in the OpenCV basis (+z forward), which is what :class:`CameraSpec`
    stores. Intrinsics are the device's own for the 640x480 colour stream.
    """
    data = yaml.safe_load((CALIB / "extrinsics/T_right_wrist_gripper_cam.yaml").read_text())
    T = np.asarray(data["matrix"], dtype=np.float64)
    return CameraSpec(
        name="right_wrist",
        width=640,
        height=480,
        fx=393.0687,
        fy=392.6059,
        cx=318.6762,
        cy=240.8605,
        parent_frame="right",
        xform=tuple(float(v) for v in xform_from_matrix(T)),
        near=0.005,
        far=1.5,
        channels=("rgb", "depth"),
    )


RIGHT_BASE_WORLD = np.array([0.6 - 0.3475, -0.31, 0.75 - 0.0105])
"""The right arm's base in the twin's world [m]: bench_075's surface centre
(0.6, 0, 0.75), plus YAM_CRANK_BENCH.base_offset, plus the MJCF's right_base
(0, -0.31, 0). Its axes are the world's (no rotation anywhere in that chain)."""


def _overhead_camera() -> CameraSpec:
    """The overhead ZED-M (S/N 16347230), where the eye-to-hand solve put it.

    ``T_rightbase_overhead`` (yam-bimanual-calib, read live; run_055, 2026-11-01, DANIILIDIS)
    is the camera in the right base frame, OpenCV basis -- the board corners it
    was solved from were detected in the ZED's left rectified image, whose
    intrinsics at 1280x720 are recorded in the same file and used here. The
    right base is used rather than the left: the work arm's loop is the one the
    graph's geometry is measured against.
    """
    data = yaml.safe_load((CALIB / "extrinsics/T_rightbase_overhead.yaml").read_text())
    T = np.eye(4)
    T[:3, 3] = RIGHT_BASE_WORLD
    T = T @ np.asarray(data["matrix"], dtype=np.float64)
    k = data["metadata"]["intrinsics"]
    return CameraSpec(
        name="overhead",
        width=int(k["width"]),
        height=int(k["height"]),
        fx=float(k["fx"]),
        fy=float(k["fy"]),
        cx=float(k["cx"]),
        cy=float(k["cy"]),
        xform=tuple(float(v) for v in xform_from_matrix(T)),
        near=0.05,
        far=4.0,
        channels=("rgb", "depth"),
    )


_varied = get_suite("surface_prep").variant("wipe_varied")

WIPE = replace(
    _varied,
    name="wipe",
    embodiment=YAM_CRANK_BENCH.name,
    # The native pairing names the embodiment too; work/support roles, actuation and
    # cross-arm collisions are kept as surface_prep states them.
    bindings=(replace(_varied.bindings[0], embodiment=YAM_CRANK_BENCH.name), *_varied.bindings[1:]),
    # The hand comes with the embodiment (its ArmSpecs name crank_4310_bench).
    gripper="",
    cameras=(_overhead_camera(), _wrist_camera()),
)

BENCH_SURFACE_PREP = register_suite(
    TaskSuite(
        name="bench_surface_prep",
        variants=(WIPE,),
        description="surface_prep as the twin of the shamakg YAM bench: crank hands, YAM v1, right wrist D405 only.",
        provenance=(
            "surface_prep/wipe_varied with the embodiment, hand and camera rig replaced by this bench's, "
            "from ~/bosch-crate/yam-bimanual-calib (config.yaml, extrinsics/)."
        ),
    )
)
