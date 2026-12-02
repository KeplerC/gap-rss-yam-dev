"""Carry the held piece over its compartment, lay it along the divider, let go.

**The hand keeps the attitude it picked with and only turns about the vertical.**
The pick leaned the fingers outward about the jaw line (``approach_tilt_deg``),
and a straight-down hand cannot be held over either compartment on this bench:
the twin's own IK puts it 12-70 mm / 15-35 deg off at every carry height over
the right compartment (0.51 m from the right base) and off above z=0.82 over
the left one, while the same hand leaned 25 deg outward holds to the
millimetre (reach probe, 2026-12-01). Keeping the pick's attitude also keeps
the piece lying flat in the jaws, so it is let go level. So the place rotation
is the carried one turned about world z by just enough to put the jaw line
square to the divider -- whichever of the two such turns is smaller (the
other half-turn of this wrist was 20-45 deg off in every probe).

**Where the hand goes.** The survey gave a slot for the piece's MIDDLE; the
hand holds it ``object_offset`` away from that, and the offset turns with the
hand. So the hand goes to ``slot - R(turn) offset``.

**Where it lets go.** Above the tray, not in it: the pad tips stop
``release_clearance_m`` over the higher of the rim and the divider (both read
by the overhead, whose depth reads high -- more margin), and the jaws open only
``release_open_m`` wider than the piece. The divider is a ruler laid on the
tray, and jaws closed across a piece lying along it point straight at it. The
hover above that is low (a few cm), because the higher the hand, the less of
the compartment it can reach; if even that does not hold, the hover alone
leans further out (``extra_lean_deg``) and the descent levels it again.

The descent and the retreat walk the cascade ``return_sponge`` does: straight
line holding the roll, straight line not holding it, then the endpoint-pinned
joint reaches -- a refused straight line is about the line, not the pose.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext


def _shared() -> Any:
    path = Path(__file__).resolve().parent.parent / "perceive" / "cutlery_geometry.py"
    spec = importlib.util.spec_from_file_location(f"_cutlery_geometry_{id(path)}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Output(TypedDict):
    released: bool
    release_pose: dict[str, Any]
    wrist_turn_deg: float


def _reaches(plan: Any, tolerance: float, needs_planned: bool, max_rotation_rad: float = 10.0) -> bool:
    plan = plan or {}
    if not isinstance(plan, dict) or not plan.get("trajectory"):
        return False
    if needs_planned and not plan.get("planned"):
        return False
    error = plan.get("position_error_m")
    if error is not None and float(error) > float(tolerance):
        return False
    return float(plan.get("rotation_error_rad") or 0.0) <= float(max_rotation_rad)


def _plan(ctx: NodeContext, end: dict[str, Any], arm_id: int, tolerance: float, waypoints: int,
          max_rotation_rad: float) -> dict[str, Any] | None:
    gate = max(float(tolerance), 0.02)
    for tool, kwargs, needs_planned in (
        ("motion.plan_linear", {"end": end, "orientation": "lock", "tolerance": float(tolerance),
                                "num_waypoints": int(waypoints)}, True),
        ("motion.plan_linear", {"end": end, "orientation": "axis", "tolerance": gate,
                                "num_waypoints": int(waypoints)}, True),
        ("motion.plan_joint", {"pose": end, "orientation": "lock"}, False),
        ("motion.plan_joint", {"pose": end, "orientation": "axis"}, False),
    ):
        plan = ctx.tool(tool, arm_id=arm_id, **kwargs)
        if _reaches(plan, gate, needs_planned, max_rotation_rad if kwargs["orientation"] == "lock" else 10.0):
            return plan
    return None


def run(
    ctx: NodeContext,
    bin: dict[str, Any],
    slot: dict[str, float],
    object_offset: dict[str, float],
    grip_width: float,
    arm_id: int = 0,
    release_clearance_m: float = 0.015,
    hover_rises_m: list[float] | None = None,
    extra_lean_deg: list[float] | None = None,
    release_open_m: float = 0.025,
    retreat_m: float = 0.06,
    settle_steps: int = 30,
    max_rotation_error_rad: float = 0.15,
) -> Output:
    geo = _shared()
    if not bin or not slot:
        raise ValueError("no compartment to place into")
    rises = [float(v) for v in (hover_rises_m or (0.06, 0.04, 0.025))]
    leans = [0.0] + [float(v) for v in (extra_lean_deg or (10.0, 20.0))]
    carried = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
    R_carried = geo.rotation_matrix(carried["rotation"])

    # The hand's own jaw and finger axes, read off this hand's grasp frame for
    # heading 0 (jaws closing along world +x, fingers straight down).
    zero = geo.rotation_matrix(ctx.tool("robot.grasp_frame", close_heading_deg=0.0, arm_id=arm_id)["rotation"])
    close_tool = zero.T @ np.array([1.0, 0.0, 0.0])
    finger_tool = zero.T @ np.array([0.0, 0.0, -1.0])
    now = geo.heading_deg(R_carried @ close_tool)
    square = geo.heading_deg(geo.xy(bin["axis"])) + 90.0
    turns = sorted((geo.wrap_deg(square + half - now) for half in (0.0, 180.0)), key=abs)

    home = ctx.tool("robot.describe_arm", arm_id=arm_id)["home_pose"]["position"]
    base_xy = np.array([float(home["x"]), float(home["y"])])
    offset = geo.xy(object_offset)
    centre = geo.xy(slot)
    top_z = float(bin.get("top_z", bin.get("rim_z")))
    release_z = top_z + float(release_clearance_m)

    chosen = None
    for turn in turns:
        R_place = geo.axis_angle([0.0, 0.0, 1.0], turn) @ R_carried
        hand_xy = centre - geo.rotate2(offset, turn)
        jaw = R_place @ close_tool
        outward = np.append(hand_xy - base_xy, 0.0)
        for lean in leans:
            R_hover = R_place
            if lean:
                # about the jaw line, whichever way tips the fingers further out
                plus = geo.axis_angle(jaw, lean)
                minus = geo.axis_angle(jaw, -lean)
                R_hover = (plus if (plus @ R_place @ finger_tool) @ outward > (minus @ R_place @ finger_tool) @ outward
                           else minus) @ R_place
            for rise in rises:
                hover = {"position": {"x": float(hand_xy[0]), "y": float(hand_xy[1]), "z": float(release_z + rise)},
                         "rotation": geo.mat_to_quat(R_hover)}
                plan = ctx.tool("motion.plan_joint", pose=hover, arm_id=arm_id, orientation="lock")
                if _reaches(plan, 0.02, False, max_rotation_error_rad):
                    chosen = (turn, R_place, hand_xy, plan, rise, lean)
                    break
            if chosen:
                break
        if chosen:
            break
    if chosen is None:
        raise ValueError(f"no hover over the {bin.get('side', '')} compartment plans for arm {arm_id}")
    turn, R_place, hand_xy, plan, rise, lean = chosen
    print(f"[place] over the {bin.get('side', '')} compartment {rise * 100:.1f} cm above the release height"
          f"{f', leaned {lean:.0f} deg further out' if lean else ''}, wrist turned {turn:+.0f} deg; hand at "
          f"({hand_xy[0]:.3f}, {hand_xy[1]:.3f}) puts the piece's middle on ({centre[0]:.3f}, {centre[1]:.3f})")
    ctx.tool("robot.execute_trajectory", trajectory=plan["trajectory"], arm_id=arm_id)

    target = {"position": {"x": float(hand_xy[0]), "y": float(hand_xy[1]), "z": float(release_z)},
              "rotation": geo.mat_to_quat(R_place)}
    descent = _plan(ctx, target, arm_id, 0.01, 10, max_rotation_error_rad)
    if descent is None:
        raise ValueError("no descent to the release height over the compartment")
    ctx.tool("robot.execute_trajectory", trajectory=descent["trajectory"], arm_id=arm_id)

    released = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
    ctx.tool("robot.set_grip", width_m=float(grip_width) + float(release_open_m), arm_id=arm_id,
             ramp_steps=24, settle_steps=int(settle_steps))
    ctx.tool("robot.wait_steps", steps=int(settle_steps))
    p = released["position"]
    print(f"[place] let go at ({float(p['x']):.3f}, {float(p['y']):.3f}, {float(p['z']):.3f}), "
          f"{(float(p['z']) - top_z) * 1000:.0f} mm over the rim/divider top (z={top_z:.3f})")

    up = {"position": dict(released["position"]), "rotation": dict(released["rotation"])}
    up["position"]["z"] = float(up["position"]["z"]) + float(retreat_m)
    retreat = _plan(ctx, up, arm_id, 0.02, 8, 10.0)
    if retreat is not None:
        ctx.tool("robot.execute_trajectory", trajectory=retreat["trajectory"], arm_id=arm_id)
    else:
        print("[place] no retreat planned; homing from here")
    return {"released": True, "release_pose": released, "wrist_turn_deg": float(turn)}
