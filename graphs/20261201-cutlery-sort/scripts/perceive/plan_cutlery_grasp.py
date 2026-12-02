"""A top-down grasp across a fork's or spoon's handle, from the closest view there is.

The survey chose the piece from the overhead camera. Here it is found again in
``camera_name`` -- the right wrist D405 once ``look_from_above`` has stood it
over the piece, or the overhead itself for the left arm, which has no camera
of its own -- as the mask of that class whose footprint lies nearest the
survey's. Nothing matching in view means the survey's own geometry is used.

**How deep the fingers go is the whole grasp.** A fork lies a few millimetres
tall, so the pad tips (the crank hand's TCP, i2rt's grasp_site) are sent to
the mat itself: ``tip_clearance_m`` above it, less ``reach_bias_m`` because this
bench's hand has landed 5-7 mm out of a planned grasp (studio15-17). Pressing a
millimetre into the foam mat costs nothing; stopping 5 mm over a 3 mm handle
misses it. The mat height is:

- from the wrist D405: the depth of the mat in a ring round the piece, if it is
  no more than ``max_surface_rise_m`` above the stated height (nor more than
  ``max_surface_dev_m`` below it). From the look pose (0.35 m over, roll 135 deg)
  it read 9-11 mm above the stated 0.7618 on all four forks of studio19
  (2026-12-01), and grasps sent to that height closed over the forks; a reading
  that high is the camera at that pose, not the mat, so the stated height stands;
- otherwise ``mat_z_hint`` -- a wrist reading made earlier in the run -- and
  failing that the stated ``surface_z_m``. The overhead ZED reads the mat
  5-12 mm high (yam-bimanual-calib, 2026-12-01), so its depth is only logged.

The jaws close across the handle (the footprint's short axis at the grasp
slice). They come down only ``pre_open_margin_m`` wider than it: the pieces lie
6-8 cm apart, and a fully open crank hand reaches over half of that each side.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext


def _shared() -> Any:
    path = Path(__file__).with_name("cutlery_geometry.py")
    spec = importlib.util.spec_from_file_location(f"_cutlery_geometry_{id(path)}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CLASS_QUERIES = {"fork": ("fork",), "spoon": ("spoon",)}


class Output(TypedDict):
    grasp_pose: dict[str, Any]
    grasp_rotation_flipped: dict[str, float]
    approach_dir: dict[str, float]
    grip_width: float
    pre_open_width: float
    pick_pose: dict[str, Any]
    object_offset: dict[str, float]
    mat_z: float
    camera: str
    close_heading_deg: float


def _match(geo: Any, ctx: NodeContext, frame: dict[str, Any], queries: tuple[str, ...], plane_z: float,
           seed: np.ndarray, seed_length: float, score_min: float, radius: float,
           profile_args: dict[str, float]) -> tuple[dict[str, Any], np.ndarray] | None:
    best = None
    for score, mask, _query in geo.segment(ctx, frame, queries, score_min, max_results=8):
        shape = geo.profile(geo.footprint(mask, frame, plane_z), **profile_args)
        if shape is None:
            continue
        miss = float(np.linalg.norm(np.asarray(shape["center"]) - seed))
        if miss > radius or abs(shape["length_m"] - seed_length) > 0.5 * seed_length:
            continue
        if best is None or miss < best[0]:
            best = (miss, {**shape, "score": score}, mask)
    if best is None:
        return None
    print(f"[plan] matched the survey's piece in {frame.get('name')!r} {best[0] * 1000:.0f} mm from where it was "
          f"seen (score {best[1]['score']:.2f})")
    return best[1], best[2]


def _ring_z(geo: Any, frame: dict[str, Any], mask: np.ndarray, near_z: float, band_m: float) -> float | None:
    """Median height of the surface a few pixels outside the mask."""
    ring = geo.dilate(mask, 30) & ~geo.dilate(mask, 8)
    points = geo.depth_points(frame, ring, stride=2)
    if len(points) < 40:
        return None
    z = points[:, 2]
    z = z[np.abs(z - near_z) < band_m]
    return float(np.median(z)) if z.size >= 40 else None


def run(
    ctx: NodeContext,
    cameras: Any,
    target: dict[str, Any],
    target_class: str = "fork",
    arm_id: int = 0,
    camera_name: str = "right_wrist",
    surface_z_m: float = 0.7618,
    mat_z_hint: float = 0.0,
    max_surface_dev_m: float = 0.015,
    max_surface_rise_m: float = 0.0,
    object_height_m: float = 0.004,
    score_min: float = 0.15,
    match_radius_m: float = 0.06,
    grasp_from_head_fraction: float = 0.45,
    max_grip_width_m: float = 0.022,
    tip_clearance_m: float = 0.003,
    reach_bias_m: float = 0.004,
    pre_open_margin_m: float = 0.03,
    approach_tilt_deg: float = 0.0,
    pad_half_width_m: float = 0.0127,
) -> Output:
    geo = _shared()
    if not target:
        raise ValueError("no target to plan a grasp on")
    queries = CLASS_QUERIES.get(target_class, (target_class,))
    profile_args = {"from_head_fraction": float(grasp_from_head_fraction), "max_grip_width_m": float(max_grip_width_m)}
    stated = float(surface_z_m)
    hint = float(mat_z_hint or 0.0)
    mat_z = hint if hint > 0.0 and -float(max_surface_dev_m) <= hint - stated <= float(max_surface_rise_m) else stated
    seed = geo.xy(target["center"])

    shape = None
    used = "survey"
    frame = geo.camera(cameras, camera_name) if camera_name else None
    if frame is not None:
        found = _match(geo, ctx, frame, queries, mat_z + float(object_height_m), seed, float(target["length_m"]),
                       float(score_min), float(match_radius_m), profile_args)
        if found is not None:
            shape, mask = found
            used = str(camera_name)
            measured = _ring_z(geo, frame, mask, stated, 0.03)
            if measured is None:
                print(f"[plan] no depth round the {target_class} in {camera_name!r}; mat at z={mat_z:.4f}")
            elif "wrist" in str(camera_name) and -float(max_surface_dev_m) <= measured - stated <= float(max_surface_rise_m):
                print(f"[plan] the mat round it reads z={measured:.4f} in {camera_name!r} "
                      f"({(measured - stated) * 1000:+.1f} mm off the stated)")
                if abs(measured - mat_z) > 0.001:
                    mat_z = measured
                    # the footprint was cast at the old height; cast it again
                    shape = geo.profile(geo.footprint(mask, frame, mat_z + float(object_height_m)), **profile_args) or shape
            else:
                print(f"[plan] {camera_name!r} reads the mat at z={measured:.4f} "
                      f"({(measured - stated) * 1000:+.1f} mm off the stated); standing on z={mat_z:.4f}")
        else:
            print(f"[plan] no {target_class} near ({seed[0]:.3f}, {seed[1]:.3f}) in {camera_name!r}; "
                  "using the survey's geometry")
    if shape is None:
        shape = {
            "center": seed,
            "grasp": geo.xy(target["grasp"]),
            "axis": geo.xy(target["axis"]),
            "normal": geo.xy(target["normal"]),
            "grip_width_m": float(target["grip_width_m"]),
            "length_m": float(target["length_m"]),
            "head_width_m": float(target.get("head_width_m", 0.0)),
        }

    hand = ctx.tool("robot.describe_gripper", arm_id=arm_id)
    max_width = float(hand["max_grasp_width_m"])
    min_width = float(hand["min_grasp_width_m"])
    width = float(shape["grip_width_m"])
    if width > 0.92 * max_width:
        raise ValueError(f"the {target_class}'s handle reads {width * 1000:.0f} mm across, past the hand's "
                         f"{max_width * 1000:.0f} mm")
    width = max(width, min_width)
    pre_open = min(float(hand["span_m"]), width + float(pre_open_margin_m))

    normal = np.asarray(shape["normal"], dtype=np.float64)
    heading = geo.heading_deg(normal)
    approach = np.array([0.0, 0.0, -1.0])
    if float(approach_tilt_deg) > 0.0:
        # Lean about the closing axis, away from the arm (as the sponge pick did
        # for a far reach); the pads still meet the handle's two edges square.
        home = ctx.tool("robot.describe_arm", arm_id=arm_id)["home_pose"]["position"]
        outward = np.asarray(shape["grasp"]) - np.array([float(home["x"]), float(home["y"])])
        slot = np.array([-normal[1], normal[0]])
        if float(slot @ outward) < 0.0:
            slot = -slot
        t = math.radians(float(approach_tilt_deg))
        approach = np.array([math.sin(t) * slot[0], math.sin(t) * slot[1], -math.cos(t)])
    frame_q = ctx.tool(
        "robot.grasp_frame",
        approach={"x": float(approach[0]), "y": float(approach[1]), "z": float(approach[2])},
        close_heading_deg=heading,
        arm_id=arm_id,
    )
    grasp = np.asarray(shape["grasp"], dtype=np.float64)
    grasp_z = mat_z + float(tip_clearance_m) - float(reach_bias_m)
    # Leaning, the pads' bottom edge tilts with them, and its downhill corner
    # stands lower than the tool point (on the edge's middle) by this much.
    # The crank pad face is 25.4 mm along that edge (i2rt's model).
    grasp_z += float(pad_half_width_m) * math.sqrt(max(0.0, 1.0 - float(approach[2]) ** 2))
    rotation = dict(frame_q["rotation"])
    offset = np.asarray(shape["center"], dtype=np.float64) - grasp
    print(
        f"[plan] {target_class} via {used}: grasp ({grasp[0]:.3f}, {grasp[1]:.3f}) z={grasp_z:.4f} "
        f"(mat {mat_z:.4f}, lean {float(approach_tilt_deg):.0f} deg), {width * 1000:.0f} mm across at {heading:.0f} deg, pre-open {pre_open * 1000:.0f} mm; "
        f"{shape['length_m'] * 1000:.0f} mm long, its middle {np.linalg.norm(offset) * 1000:.0f} mm from the grasp"
    )
    return {
        "grasp_pose": {"position": {"x": float(grasp[0]), "y": float(grasp[1]), "z": float(grasp_z)},
                       "rotation": rotation},
        "grasp_rotation_flipped": dict(frame_q["rotation_flipped"]),
        "approach_dir": {"x": float(approach[0]), "y": float(approach[1]), "z": float(approach[2])},
        "grip_width": float(width),
        "pre_open_width": float(pre_open),
        "pick_pose": {"position": {"x": float(grasp[0]), "y": float(grasp[1]), "z": float(mat_z)},
                      "rotation": rotation},
        "object_offset": {"x": float(offset[0]), "y": float(offset[1])},
        "mat_z": float(mat_z),
        "camera": used,
        "close_heading_deg": float(heading),
    }
